"""Adapter directory discovery shared by GPU and stub backends."""

from __future__ import annotations

import os


def discover_adapter_names(adapter_dir: str) -> list[str]:
    if not os.path.isdir(adapter_dir):
        return []
    names: list[str] = []
    for name in sorted(os.listdir(adapter_dir)):
        final = os.path.join(adapter_dir, name, "model", "lora_adapter")
        if os.path.isdir(final):
            names.append(name)
    return names
