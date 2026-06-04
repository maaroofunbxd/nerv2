import logging
import os
import threading
import time

from gliner2_onnx import GLiNER2ONNXRuntime, Entity

from ner.utils.text_processing import lemmatize_text_wordnet

# Same as entity-extraction ner/gliner_ner/gliner_product_type_checks.DEFAULT_ENTITY_LABELS
DEFAULT_ENTITY_LABELS = ("product_type", "modifier")

_DEFAULT_ENRICHED_REL = os.path.join(
    os.path.dirname(os.path.realpath(__file__)),
    "..",
    "dict_extractor",
    "lookUpDictionaries",
    "enriched_product_type",
)


def _enriched_product_type_path() -> str:
    return os.environ.get("ENRICHED_PRODUCT_TYPE_PATH", _DEFAULT_ENRICHED_REL)


def _onnx_providers() -> list[str]:
    """
    ONNX Runtime execution providers from GLINER_ONNX_PROVIDERS (comma-separated).
    Examples:
      CPUExecutionProvider
      CUDAExecutionProvider,CPUExecutionProvider
    """
    raw = os.environ.get("GLINER_ONNX_PROVIDERS", "").strip()
    if not raw:
        return ["CPUExecutionProvider"]
    return [p.strip() for p in raw.split(",") if p.strip()]


def _log_onnx_provider_config(requested: list[str]) -> None:
    import onnxruntime as ort

    available = ort.get_available_providers()
    logging.info("ONNX Runtime available providers: %s", available)
    logging.info("ONNX Runtime requested providers (GLINER_ONNX_PROVIDERS): %s", requested)
    missing = [p for p in requested if p not in available]
    if missing:
        logging.warning(
            "Requested ONNX providers not available in this environment: %s — "
            "ORT will use the first available fallback (typically CPU).",
            missing,
        )


def _load_enriched_product_type_map(path: str) -> dict:
    """
    Map canonical key -> first original line from the file.
    Canonical key is lemmatize_text_wordnet(entry).replace(" ", "").
    """
    if not os.path.isfile(path):
        logging.warning("enriched_product_type lookup file not found at %s", path)
        return {}
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            entry = line.strip()
            if not entry:
                continue
            key = lemmatize_text_wordnet(entry).replace(" ", "")
            if key not in out:
                out[key] = entry
    return out


class GLiNERNER:
    """
    Thin wrapper around GLiNER2ONNXRuntime (entity-extraction ner/gliner_ner/gliner_model.py).
    ONNX weights are loaded lazily on first prediction so the process can start without a model dir.
    """

    def __init__(self, model_dir: str):
        self._model_dir = model_dir.rstrip("/") + "/"
        self._runtime = None
        self._runtime_lock = threading.Lock()
        self._providers = _onnx_providers()
        _log_onnx_provider_config(self._providers)
        if not os.path.isdir(model_dir) or not os.listdir(model_dir):
            logging.warning(
                "GLiNER model directory is missing or empty: %s — first /tag request will fail until weights are present.",
                model_dir,
            )
        self._product_type_canonical_to_original = _load_enriched_product_type_map(_enriched_product_type_path())
        logging.info(
            "Loaded %d distinct canonical enriched_product_type keys",
            len(self._product_type_canonical_to_original),
        )

    def preload(self) -> float:
        """Load ONNX sessions once (avoids concurrent first-request load under gunicorn threads). Returns seconds."""
        t0 = time.perf_counter()
        _ = self.runtime
        elapsed = time.perf_counter() - t0
        logging.info("GLiNER ONNX preload finished in %.2fs", elapsed)
        return elapsed

    @property
    def runtime(self) -> GLiNER2ONNXRuntime:
        if self._runtime is not None:
            return self._runtime
        with self._runtime_lock:
            if self._runtime is None:
                logging.info(
                    "Loading GLiNER ONNX model from %s (providers=%s)",
                    self._model_dir,
                    self._providers,
                )
                load_t0 = time.perf_counter()
                self._runtime = GLiNER2ONNXRuntime(self._model_dir, providers=self._providers)
                logging.info(
                    "GLiNER ONNX model loaded in %.2fs from %s",
                    time.perf_counter() - load_t0,
                    self._model_dir,
                )
                try:
                    active = self._runtime.encoder.get_providers()
                    logging.info("ONNX Runtime active provider(s) after load: %s", active)
                except Exception as e:  # noqa: BLE001
                    logging.warning("Could not read active ONNX providers from session: %s", e)
        return self._runtime

    def _entities_to_bio_tuples(self, text: str, entities) -> list:
        tokens = text.split()
        if not tokens:
            return []

        char_to_tok = {}
        pos = 0
        for tok_idx, tok in enumerate(tokens):
            for _ in tok:
                char_to_tok[pos] = tok_idx
                pos += 1
            pos += 1

        n = len(tokens)
        best_score = [-1.0] * n
        best_label = [None] * n
        best_ent_id = [None] * n

        for ent_id, ent in enumerate(entities):
            start_tok = char_to_tok.get(ent.start)
            end_tok = char_to_tok.get(ent.end - 1, start_tok)
            if start_tok is None:
                continue
            label = ent.label.upper()
            score = float(ent.score)
            for i in range(start_tok, end_tok + 1):
                if score > best_score[i]:
                    best_score[i] = score
                    best_label[i] = label
                    best_ent_id[i] = ent_id

        result = []
        for i in range(n):
            if best_label[i] is None:
                result.append((tokens[i], "OTHER", -1.0))
                continue
            is_begin = (
                i == 0
                or best_ent_id[i] != best_ent_id[i - 1]
                or best_label[i] != best_label[i - 1]
            )
            prefix = "B" if is_begin else "I"
            result.append((tokens[i], f"{prefix}-{best_label[i]}", best_score[i]))
        return result

    def _lookup_product_type(self, text: str):
        if not text:
            return None
        key = lemmatize_text_wordnet(text).replace(" ", "")
        dict_original = self._product_type_canonical_to_original.get(key)
        if dict_original is None:
            return None

        logging.debug(
            "enriched_product_type variant-match query=%r -> dict=%r",
            text,
            dict_original,
        )
        entities = [
            Entity(
                text=dict_original,
                label="product_type",
                start=0,
                end=len(dict_original),
                score=1.0,
            )
        ]
        return entities, dict_original

    def _process_dictionary_lookups(self, texts: list, results: list) -> tuple[list, list]:
        """CPU Fast-Track: Resolves dictionary cache hits and filters out GPU candidates."""
        gpu_texts = []
        gpu_indices = []
        
        for i, text in enumerate(texts):
            lookup = self._lookup_product_type(text)
            if lookup is not None:
                # Fast path: Process instantly using local dictionary
                entities, dict_original = lookup
                results[i] = self._entities_to_bio_tuples(dict_original, entities)
            else:
                # Slow path: Schedule for parallel GPU tensor execution
                gpu_texts.append(text)
                gpu_indices.append(i)
                
        return gpu_texts, gpu_indices

    def _process_gpu_inference(self, gpu_texts: list, gpu_indices: list, entity_labels: list, results: list) -> None:
        """GPU Track: Passes the raw text array to ONNX and maps the 2D tensor outputs back."""
        # Crucial: Pass the raw list directly to the core runtime with zero loops
        all_raw_entities = self.runtime.extract_entities(gpu_texts, entity_labels)
        
        # In-place mapping back to their original spots in the pre-allocated results array
        for text, entities, original_index in zip(gpu_texts, all_raw_entities, gpu_indices):
            results[original_index] = self._entities_to_bio_tuples(text, entities)

    def predict(self, text: str, entity_labels: list, clean_text: bool = False) -> list:
        """Legacy / Unit Test Helper: Wraps a single query string into the batch pipeline."""
        return self.batch_predict([text], entity_labels, clean_text)[0]

    def batch_predict(self, texts: list, entity_labels: list, clean_text: bool = False) -> list:
        """Master Orchestrator: Combines dictionary lookups and true GPU array processing."""
        # 1. Pre-allocate results array to guarantee original client order is preserved
        results = [None] * len(texts)
        
        # 2. Extract and resolve lookups on the CPU
        gpu_texts, gpu_indices = self._process_dictionary_lookups(texts, results)
            
        # 3. Fire remaining cache-misses to the GPU in a single hardware cycle
        if gpu_texts:
            self._process_gpu_inference(gpu_texts, gpu_indices, entity_labels, results)
            
        return results

    # B. THE OLD SEQUENTIAL WAY (FOR COMPARISON)
    def legacy_predict(self, text: str, entity_labels: list) -> list:
        """Returns a list of (word, BIO-tag, score) tuples for a single query."""
        lookup = self._lookup_product_type(text)
        if lookup is None:
            entities = self.runtime.extract_entities(text, entity_labels)
            return self._entities_to_bio_tuples(text, entities)

        entities, dict_original = lookup
        return self._entities_to_bio_tuples(dict_original, entities)

    def legacy_batch_predict_loop(self, texts: list, entity_labels: list) -> list:
        return [self.legacy_predict(text, entity_labels) for text in texts]
