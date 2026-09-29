"""Adapter directory discovery shared by GPU and stub backends."""

from __future__ import annotations

from ner.multi_lora.layout import discover_sites


def discover_adapter_names(adapter_dir: str) -> list[str]:
    return list(discover_sites(adapter_dir))
