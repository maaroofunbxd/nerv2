from __future__ import annotations

from pydantic import BaseModel


class NERRequest(BaseModel):
    text: str
    adapter_id: str
    threshold: float = 0.5


class Entity(BaseModel):
    text: str
    label: str
    score: float


class NERResponse(BaseModel):
    entities: list[Entity]
    adapter_id: str
    labels: list[str]
    latency_ms: float
    worker_id: int
    inference_path: str
