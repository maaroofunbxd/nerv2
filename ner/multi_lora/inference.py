from __future__ import annotations

from typing import Protocol

from ner.multi_lora.schemas import NERResponse


class InferenceBackend(Protocol):
    loaded_adapters: set[str]
    adapter_labels: dict[str, list[str]]

    def start(self) -> None: ...

    def stop(self) -> None: ...

    async def predict(self, text: str, adapter_id: str, threshold: float) -> NERResponse: ...

    def health_details(self) -> dict[str, object]: ...
