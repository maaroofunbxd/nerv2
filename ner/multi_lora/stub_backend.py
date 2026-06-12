"""CPU stub backend: exercises HTTP/tag pipeline without PyTorch or CUDA."""

from __future__ import annotations

import asyncio
from typing import Any

from ner.multi_lora.adapters import discover_adapter_names
from ner.multi_lora.schemas import Entity, NERResponse


class StubBackend:
    """Deterministic fake NER for local dev and CI smoke tests."""

    def __init__(self, adapter_dir: str, base_labels: list[str]):
        self.adapter_dir = adapter_dir
        self.base_labels = list(base_labels)
        self.loaded_adapters: set[str] = set()
        self.adapter_labels: dict[str, list[str]] = {"base": list(base_labels)}

    def start(self) -> None:
        names = discover_adapter_names(self.adapter_dir)
        if not names:
            raise RuntimeError(f"No adapters discovered under {self.adapter_dir}")
        self.loaded_adapters = set(names)
        for name in names:
            self.adapter_labels[name] = list(self.base_labels)

    def stop(self) -> None:
        pass

    async def predict(self, text: str, adapter_id: str, threshold: float) -> NERResponse:
        del threshold  # accepted for API parity; stub ignores it
        await asyncio.sleep(0)
        tokens = text.split()
        raw_entities: list[dict[str, Any]] = []
        if tokens:
            raw_entities.append({"text": tokens[0], "label": self.base_labels[0], "score": 0.95})
        if len(tokens) > 1 and len(self.base_labels) > 1:
            raw_entities.append(
                {
                    "text": " ".join(tokens[1:]),
                    "label": self.base_labels[1],
                    "score": 0.85,
                }
            )
        entities = [Entity(**ent) for ent in raw_entities]
        labels = self.adapter_labels.get(adapter_id, self.base_labels)
        return NERResponse(
            entities=entities,
            adapter_id=adapter_id,
            labels=labels,
            latency_ms=0.0,
            worker_id=-1,
            inference_path="stub",
        )

    def health_details(self) -> dict[str, object]:
        return {
            "device": "cpu",
            "startup_ms": 0,
        }
