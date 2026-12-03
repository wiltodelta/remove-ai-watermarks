"""Bounded neighboring context for independent-channel audio transforms."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from numpy.typing import NDArray


def transform_chunks(
    chunks: Iterable[NDArray[Any]],
    transform: Callable[[NDArray[Any]], NDArray[Any]],
    *,
    context_frames: int,
) -> Iterator[NDArray[Any]]:
    """Apply a transform with input context, retaining exact central frame counts."""
    import numpy as np

    if context_frames < 1:
        raise ValueError("Audio context must contain at least one frame")
    iterator = iter(chunks)

    def block(value: NDArray[Any]) -> NDArray[Any]:
        array = np.asarray(value, dtype=np.float32)
        if array.ndim != 2 or not array.shape[0] or not array.shape[1] or not np.isfinite(array).all():
            raise ValueError("Audio chunks must contain finite nonempty sample frames")
        return array

    try:
        value = next(iterator, None)
        if value is None:
            return
        current = block(value)
        previous = current[:0]
        while True:
            value = next(iterator, None)
            following = None if value is None else block(value)
            if following is not None and len(current) < context_frames:
                raise ValueError("Nonfinal audio chunks must contain enough transform context")
            right = current[:0] if following is None else following[:context_frames]
            padded = np.concatenate((previous, current, right), axis=0)
            result = np.asarray(transform(padded), dtype=np.float32)
            if result.shape != padded.shape or not np.isfinite(result).all():
                raise RuntimeError("Audio transform changed shape or returned nonfinite samples")
            yield result[len(previous) : len(previous) + len(current)]
            if following is None:
                break
            previous = current[-context_frames:].copy()
            current = following
    finally:
        close = getattr(iterator, "close", None)
        if callable(close):
            close()


def run_chunked_model_stem(
    stem: Any,
    *,
    hop: int,
    max_single_pass_frames: int,
    core_hops: int,
    context_hops: int,
    run_window: Callable[[Any], Any],
    label: str,
) -> Any:
    """Decode one hop-aligned model-grid stem, chunking tracks above ``max_single_pass_frames``."""
    import numpy as np

    total = int(stem.shape[0])
    if total <= max_single_pass_frames:
        decoded = run_window(stem)
        if decoded.shape[0] < total:
            raise RuntimeError(f"{label} returned fewer samples than expected for the padded model grid")
        return decoded[:total]

    core_frames = hop * core_hops
    ctx_frames = hop * context_hops
    fade_frames = ctx_frames // 2
    fade_w = (
        np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, fade_frames, endpoint=False, dtype=np.float32)) ** 2
        if fade_frames > 0
        else None
    )
    out = np.empty(total, dtype=np.float32)
    for core_start in range(0, total, core_frames):
        core_end = min(total, core_start + core_frames)
        win_start = 0 if core_start == 0 else core_start - ctx_frames
        win_end = min(total, core_end + ctx_frames)
        expected_win = win_end - win_start
        dec = run_window(stem[win_start:win_end])
        if dec.shape[0] < expected_win:
            raise RuntimeError(f"{label} returned fewer samples than expected for chunk [{win_start}:{win_end}]")
        dec = dec[:expected_win]
        core_off = core_start - win_start
        if core_start > 0 and fade_w is not None:
            prev = out[core_start - fade_frames : core_start]
            out[core_start - fade_frames : core_start] = (1.0 - fade_w) * prev + fade_w * dec[
                core_off - fade_frames : core_off
            ]
        out[core_start:core_end] = dec[core_off : core_off + (core_end - core_start)]
    return out
