"""Single source of truth for the per-site on-disk layout.

Every path under the adapter root is derived here so that a layout change
(for example adding a region level on a shared Filestore) is a Helm-only
change: Helm points GLINER_MULTI_LORA_ADAPTER_DIR at the right root and the
code never rebuilds ``gliner/<region>/<site>`` itself.

Layout under the adapter root::

    <root>/<site_key>/model/lora_adapter/            LoRA weights
    <root>/<site_key>/data/processed/product_type    product_type lookup dict

In production the root is ``<pvc mount>/gliner[/<region>]`` (see the Helm
chart's ``adapter.region`` value). Locally it is ``./synthetic_adapters``.
"""

from __future__ import annotations

import os

_ADAPTER_ROOT_ENV_NAMES = ("GLINER_MULTI_LORA_ADAPTER_DIR", "ADAPTER_DIR")
_DEFAULT_ADAPTER_ROOT = "./synthetic_adapters"

_LORA_ADAPTER_SUBPATH = ("model", "lora_adapter")
_PRODUCT_TYPE_SUBPATH = ("data", "processed", "product_type")


def adapter_root() -> str:
    """Adapter root from the environment (first non-empty of the known names)."""
    for name in _ADAPTER_ROOT_ENV_NAMES:
        value = os.environ.get(name, "")
        if value.strip():
            return value.strip()
    return _DEFAULT_ADAPTER_ROOT


def site_dir(site_key: str, root: str | None = None) -> str:
    return os.path.join(root or adapter_root(), site_key)


def lora_adapter_dir(site_key: str, root: str | None = None) -> str:
    return os.path.join(site_dir(site_key, root), *_LORA_ADAPTER_SUBPATH)


def product_type_lookup_path(site_key: str, root: str | None = None) -> str:
    return os.path.join(site_dir(site_key, root), *_PRODUCT_TYPE_SUBPATH)


def discover_sites(root: str | None = None) -> dict[str, str]:
    """Map site_key -> LoRA adapter dir for every site with weights under ``root``.

    Returns an empty dict when the root does not exist. Sorted by site_key.
    """
    base = root or adapter_root()
    if not os.path.isdir(base):
        return {}
    found: dict[str, str] = {}
    for name in sorted(os.listdir(base)):
        candidate = lora_adapter_dir(name, base)
        if os.path.isdir(candidate):
            found[name] = candidate
    return found
