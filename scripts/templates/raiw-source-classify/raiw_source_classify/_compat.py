"""Minimal stdlib compatibility helpers for the standalone ``raiw_source_classify`` runtime."""

from __future__ import annotations

import contextlib
import importlib.util
import os
import secrets
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Generator

_heif_registered = False


def module_available(*names: str) -> bool:
    """Return True when every named Python module can be located without importing it."""
    return all(importlib.util.find_spec(name) is not None for name in names)


@contextlib.contextmanager
def staged_sibling(output: Path) -> Generator[Path, None, None]:
    """Yield an unused sibling path, atomically replacing ``output`` only on success."""
    staged = output.with_name(f".{output.stem}-{secrets.token_hex(8)}{output.suffix}")
    try:
        yield staged
        os.replace(staged, output)
    finally:
        staged.unlink(missing_ok=True)


def model_cache_dir() -> Path:
    """Return the persistent cache directory for downloaded weights."""
    root = os.environ.get("HF_HOME") or os.environ.get("XDG_CACHE_HOME")
    base = Path(root).expanduser() if root else Path.home() / ".cache"
    return base / "raiw-source-classify"


def _register_heif() -> None:
    """Register the HEIF/AVIF Pillow opener when ``pillow-heif`` is installed."""
    global _heif_registered
    if _heif_registered:
        return
    _heif_registered = True
    with contextlib.suppress(Exception):
        import pillow_heif

        pillow_heif.register_heif_opener()
