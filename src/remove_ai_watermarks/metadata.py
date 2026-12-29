"""Detect and remove AI provenance metadata from image containers.

For metadata-only operations, the heavy ML dependencies are NOT required.
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import json
import logging
import re
import struct
from typing import TYPE_CHECKING, Any, cast

from remove_ai_watermarks._internal.tc260_producers import uscc_of as uscc_of

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from pathlib import Path

from remove_ai_watermarks._internal.constants import (
    C2PA_CHUNK_TYPE,
    JPEG_SUFFIXES,
    PNG_METADATA_CHUNKS,
    PNG_SIGNATURE,
    RIFF_METADATA_CHUNKS,
)

logger = logging.getLogger(__name__)

# Smaller scan_head window for the cheap marker checks (has_ai_metadata,
# samsung_genai); the full-detail scans use scan_head's 1 MB default. Sharing
# one constant also keeps both call sites on the same memoized cache entry.
_QUICK_SCAN_BYTES = 512 * 1024

# ── Known AI metadata keys ──────────────────────────────────────────

AI_METADATA_KEYS: frozenset[str] = frozenset(
    k.lower()
    for k in [
        "parameters",
        "prompt",
        "negative_prompt",
        "workflow",
        "comfyui",
        "sd-metadata",
        "invokeai_metadata",
        "generation_data",
        "ai_metadata",
        "dream",
        "sd:prompt",
        "sd:negative_prompt",
        "sd:seed",
        "sd:steps",
        "sd:sampler",
        "sd:cfg_scale",
        "sd:model_hash",
        "c2pa",
        "c2pa_chunk",
        "Software",
    ]
)
LOCAL_GENERATION_METADATA_KEYS: frozenset[str] = frozenset(
    AI_METADATA_KEYS & {"parameters", "prompt", "negative_prompt", "workflow", "comfyui", "invokeai_metadata", "dream"}
)
TOPAZ_VIDEO_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "topazcloud",
        "topazcloud_provider",
        "topazcloud_application",
        "topazcloud_timestamp",
        "videoai",
        "videoai_provider",
        "videoai_application",
        "videoai_timestamp",
    }
)
TOPAZ_AI_DESCRIPTION = b"AI-enhanced using Topaz Labs"

AI_KEYWORDS: tuple[str, ...] = (
    "stable_diffusion",
    "comfyui",
    "automatic1111",
    "invokeai",
    "midjourney",
    "dall-e",
    "dalle",
    "imagen",
    "synthid",
    "google_ai",
    "openai",
    "c2pa",
)

# C2PA UUID used in ISOBMFF (AVIF, HEIF, MP4) ``uuid`` boxes.
# Reference: https://spec.c2pa.org/specifications/specifications/2.1/specs/C2PA_Specification.html
C2PA_UUID: bytes = bytes.fromhex("d8fec3d61b0e483c92975828877ec481")

# Kling's encoder writes an H.264 ``user_data_unregistered`` SEI message (payload
# type 5) whose payload is this UUID followed by ``kling-ai``. It lives in the coded
# stream inside ``mdat``, where no metadata box walk reaches it.
KLING_SEI_TAG: bytes = bytes.fromhex("91ca60614aee385486142d5f73f4ae2e") + b"kling-ai"


def c2pa_marker_in(data: bytes) -> bool:
    """True if ``data`` carries a real C2PA manifest marker, not just an
    incidental 4-byte ``c2pa`` substring.

    A bare ``c2pa`` byte match false-positives on compressed pixel data -- a
    recompressed PNG IDAT (or any large binary) can contain the bytes ``c2pa``
    by chance (verified 2026-05-29: 4 cleaned PNGs re-flagged this way after
    their manifest was correctly stripped). Every real manifest is JUMBF-wrapped
    (the ``jumb`` box FourCC accompanies the ``c2pa`` content type) or uses the
    standalone C2PA ``uuid`` box in ISOBMFF, so we require one of those: the
    joint ``jumb`` + ``c2pa`` match has negligible random-collision probability.
    """
    return C2PA_UUID in data or (b"jumb" in data and b"c2pa" in data.lower())


# IPTC ``digitalSourceType`` values (IPTC 2025.1) that flag AI provenance.
# Used by Instagram, Facebook, X (Twitter) to show "Made with AI" labels.
IPTC_AI_MARKERS: tuple[bytes, ...] = (
    b"trainedAlgorithmicMedia",
    b"compositeSynthetic",
    b"compositeWithTrainedAlgorithmicMedia",
)
# NOTE: bare ``algorithmicMedia`` is deliberately NOT here. That IPTC digitalSourceType
# means "created purely by an algorithm, NOT from sampled training data" (procedural /
# generative-code art) -- it is NOT AI/ML generation. Real "Made with AI" labels
# (Meta / Instagram / MidJourney) use ``trainedAlgorithmicMedia``. Including the bare
# token flagged clean procedural images as AI (is_ai=high + has_invisible_target=True ->
# a diffusion scrub of clean content), contradicting the c2pa layer, which sets
# source_type without ai_source for it (tests/test_metadata_internals.py::test_plain_algorithmic_media_not_flagged_ai).
# It is not a substring of the trained/composite tokens, so its removal does not affect
# their detection.

# IPTC Photo Metadata 2025.1 (published 2025-11-27) added explicit AI-disclosure
# XMP properties in the Iptc4xmpExt namespace. Their mere presence is an AI
# signal; ``AISystemUsed`` additionally carries the generator name. Property
# tokens verified against the IPTC 2025.1 specification.
IPTC_AI_FIELD_MARKERS: tuple[bytes, ...] = (
    b"AISystemUsed",
    b"AISystemVersionUsed",
    b"AIPromptInformation",
    b"AIPromptWriterName",
)

# ISOBMFF containers whose AI-provenance boxes ``remove_ai_metadata`` strips at
# the container level (image, video, audio -- all ISOBMFF). A content sniff
# (``ftyp``) is also accepted, so this is a fast-path hint, not the sole gate.
_ISOBMFF_EXTS: frozenset[str] = frozenset({".avif", ".heif", ".heic", ".jxl", ".mp4", ".mov", ".m4v", ".m4a"})
_STREAMING_ISOBMFF_EXTS: frozenset[str] = frozenset({".mp4", ".mov", ".m4v", ".m4a"})

# Non-ISOBMFF audio/video the ISOBMFF box walker can't reach (EBML / framed /
# RIFF / Vorbis). remove_ai_metadata strips their container metadata losslessly
# via ffmpeg (`-c copy`), using system FFmpeg or the video extra bundle.
_FFMPEG_STRIP_EXTS: frozenset[str] = frozenset(
    {".webm", ".mkv", ".mka", ".avi", ".flv", ".mp3", ".wav", ".flac", ".ogg", ".oga", ".opus", ".aac"}
)
_NON_IMAGE_MEDIA_EXTS: frozenset[str] = _STREAMING_ISOBMFF_EXTS | _FFMPEG_STRIP_EXTS

# China's mandatory AI-content labeling (TC260, the national cybersecurity
# standards committee). AI generators serving China embed an XMP block in the
# TC260 namespace -- ``<TC260:AIGC>{"Label":"1",...}``. Doubao (ByteDance) uses
# this; the same standard is mandatory for Jimeng, Kling, Qwen, Ernie, etc.,
# so the marker covers the whole China-AIGC-labeled ecosystem. Container-
# agnostic (XMP is text), so a raw-byte scan catches it in PNG/JPEG/etc.
AIGC_MARKERS: tuple[bytes, ...] = (
    b"tc260.org.cn/ns/AIGC",
    b"TC260:AIGC",
)

# TC260 AIGC-label JSON fields (the standard's labeling object). Doubao writes
# the same object as a PNG ``tEXt`` chunk keyed ``AIGC`` (raw JSON, not XMP), so
# a JSON object carrying at least one of these is accepted as a valid TC260
# label even when the namespaced XMP element is absent.
TC260_AIGC_FIELDS: frozenset[str] = frozenset(
    {
        # Producer-side schema (Doubao and most China-served generators).
        "Label",
        "ContentProducer",
        "ProduceID",
        "ContentPropagator",
        "PropagateID",
        "ReservedCode1",
        "ReservedCode2",
        # Service-provider schema (Tencent Cloud's AIGC variant): the same
        # ``{"AIGC":{...}}`` wrapper but keyed
        # ``ServiceProvider`` / ``ServiceUser`` (+ generic ``Time`` / ``ContentId``,
        # not gated on), embedded in EXIF ``ImageDescription``.
        "ServiceProvider",
        "ServiceUser",
    }
)
_TC260_CANONICAL_FIELDS: dict[str, str] = {field.casefold(): field for field in TC260_AIGC_FIELDS}
MAX_TC260_VALUE_BYTES = 1024 * 1024


def _tc260_fields(parsed: dict[object, object]) -> dict[str, str]:
    """Keep structured reserved fields as JSON rather than Python repr strings."""
    return {
        _TC260_CANONICAL_FIELDS.get(str(key).casefold(), str(key)): (
            json.dumps(item, ensure_ascii=False, separators=(",", ":")) if isinstance(item, (dict, list)) else str(item)
        )
        for key, item in parsed.items()
    }


def parse_tc260_aigc_json(value: bytes) -> dict[str, str] | None:
    """Parse a bounded JSON object carrying at least one normative TC260 field."""
    if len(value) > MAX_TC260_VALUE_BYTES:
        return None
    try:
        parsed = json.loads(value.rstrip(b"\x00 ").decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    fields = _tc260_fields(cast("dict[object, object]", parsed))
    return fields if TC260_AIGC_FIELDS & fields.keys() else None


# Higgsfield stamps every PNG it serves with this ``tEXt`` chunk key holding the
# job UUID (measured 2026-09-24; see ``_huggingface_job_impl``). It marks the
# hosting job, not a specific model -- a medium-confidence AI signal.
_HF_JOB_KEY: str = "hf-job-id"

STANDARD_METADATA_KEYS: frozenset[str] = frozenset(
    [
        "Author",
        "Title",
        "Description",
        "Copyright",
        "Creation Time",
        "Software",
        "Comment",
        "Disclaimer",
        "Source",
        "Warning",
    ]
)


def _is_ai_key(key: str) -> bool:
    """Check if a metadata key is AI-related."""
    key_lower = key.lower()
    if key_lower in AI_METADATA_KEYS:
        return True
    return any(kw in key_lower for kw in AI_KEYWORDS)


is_ai_key = _is_ai_key


def _is_ai_value(value: str) -> bool:
    """True if a metadata VALUE carries a known AI-generator token.

    Mirrors :func:`exif_generator`'s value match so removal stays in parity with
    detection: NovelAI stamps a generic ``Title``/``Source`` text chunk (an
    AI-shaped value under a non-AI key) that ``_is_ai_key`` alone would keep.
    """
    from remove_ai_watermarks._internal.constants import AI_GENERATOR_TOKENS

    cleaned = _strip_user_comment_prefix(value)
    if not cleaned:
        return False
    provenance, generator = _app_metadata_evidence(cleaned)
    if provenance is not None or generator is not None:
        return True
    value_lower = cleaned.lower()
    return (
        any(token in value_lower for token in AI_GENERATOR_TOKENS)
        or _structured_generator_from_metadata(cleaned) is not None
    )


is_ai_value = _is_ai_value


def _png_late_metadata(image_path: Path, window: int, *, strict: bool = False) -> bytes:
    """Payloads of PNG metadata chunks that start *beyond* the first ``window``
    bytes, found by seeking past the (large) ``IDAT`` pixel stream.

    A PNG encoder may append the XMP/EXIF packet after the image data, so a
    fixed first-``size`` read misses it (e.g. a TC260 AIGC label in an XMP
    ``iTXt`` chunk at ~2.7 MB). This is the PNG analogue of the ISOBMFF
    late-box scan in :func:`scan_head`. Returns only chunks past ``window`` so
    bytes already in the head are not duplicated; empty when there are none.
    ``strict=True`` propagates I/O failures to a collection-status owner.
    """
    out = bytearray()
    try:
        with open(image_path, "rb") as f:
            if f.read(8) != b"\x89PNG\r\n\x1a\n":
                return b""
            f.seek(0, 2)
            file_size = f.tell()
            pos = 8
            while True:
                f.seek(pos)
                header = f.read(8)
                if len(header) < 8:
                    break
                (length,) = struct.unpack(">I", header[:4])
                chunk_type = header[4:8]
                if chunk_type == b"IEND":
                    break
                data_start = pos + 8
                # Clamp the attacker-controlled 32-bit length to the bytes that
                # actually remain, so a malformed huge length can't allocate GBs.
                safe_length = max(0, min(length, file_size - data_start))
                if chunk_type in PNG_METADATA_CHUNKS and data_start >= window:
                    f.seek(data_start)
                    out += f.read(safe_length)
                # Advance by the CLAMPED length: a malformed/inflated `length` that
                # overshoots EOF must not push `pos` past the file and abort the scan
                # (which would silently skip a genuine AI-label chunk after it).
                pos = data_start + safe_length + 4  # data + CRC
    except OSError as exc:
        if strict:
            raise
        logger.debug("PNG late-metadata scan failed on %s: %s", image_path, exc)
        return b""
    return bytes(out)


# RIFF forms whose metadata chunks may follow the media data. C2PA puts its manifest
# in the LAST top-level chunk of every RIFF file (spec 2.4 section A.3.7), so a WAV
# or AVI longer than the head window hides it without this walk.
_RIFF_LATE_SCAN_FORMS: frozenset[bytes] = frozenset({b"WEBP", b"WAVE", b"AVI "})


def _riff_late_metadata(
    image_path: Path, window: int, *, max_total: int = 4 * 1024 * 1024, strict: bool = False
) -> bytes:
    """Payloads of RIFF metadata chunks that start *beyond* the first ``window``
    bytes, found by stepping over the (large) coded-image chunk.

    The WebP layout puts ``XMP ``/``EXIF`` AFTER the pixels, so a fixed read can stop
    before an IPTC or C2PA AI label. This is the RIFF analogue of
    :func:`_png_late_metadata`; it returns only chunks past ``window`` so bytes
    already in the head are not duplicated, and empty when there are none.

    ``max_total`` caps what a metadata scan can pull into memory, the same ceiling
    ``isobmff.scan_c2pa_region`` applies. Clamping each chunk to the bytes that remain
    is not enough on its own: a corrupt or crafted file can declare one ``XMP `` chunk
    spanning most of itself, and this runs on the memoized verdict path for images from
    arbitrary sources. A label that needs more than 4 MB of XMP does not exist.
    """
    out = bytearray()
    try:
        with open(image_path, "rb") as f:
            if f.read(4) != b"RIFF":
                return b""
            f.seek(0, 2)
            file_size = f.tell()
            f.seek(4)
            declared_size = f.read(4)
            if len(declared_size) < 4:
                return b""
            container_end = min(file_size, 8 + struct.unpack("<I", declared_size)[0])
            position = 12  # 'RIFF' + size + form type
            while position + 8 <= container_end and len(out) < max_total:
                f.seek(position)
                header = f.read(8)
                if len(header) < 8:
                    break
                chunk_type = header[:4]
                (length,) = struct.unpack("<I", header[4:8])
                start = position + 8
                # Clamp to what remains: a malformed 32-bit length must not push the
                # walk past EOF and abandon a genuine label chunk after it.
                safe_length = max(0, min(length, container_end - start))
                if chunk_type in RIFF_METADATA_CHUNKS and start >= window:
                    f.seek(start)
                    out += f.read(min(safe_length, max_total - len(out)))
                position = start + safe_length + (safe_length & 1)  # chunks are word-aligned
    except OSError as exc:
        if strict:
            raise
        logger.debug("RIFF late-metadata scan failed on %s: %s", image_path, exc)
        return b""
    return bytes(out)


def _gif_sub_block_payload(data: bytes | bytearray, start: int) -> bytes | None:
    """Concatenate GIF data sub-blocks starting at ``start``."""
    out = bytearray()
    cursor = start
    size = len(data)
    while cursor < size:
        block_len = data[cursor]
        cursor += 1
        if block_len == 0:
            return bytes(out)
        if cursor + block_len > size:
            return None
        out += data[cursor : cursor + block_len]
        cursor += block_len
    return None


def _gif_extension_metadata(ext: bytes) -> bytes:
    """Unpack one GIF comment (`0xFE`) or non-playback application (`0xFF`) extension."""
    if len(ext) < 3 or ext[0] != 0x21:
        return b""
    label = ext[1]
    if label == 0xFF and len(ext) >= 14 and ext[2] == 11:
        app_id = ext[3:14]
        if app_id in _GIF_PLAYBACK_APP_IDS or app_id == _GIF_ICC_APP_ID:
            return b""
        unpacked = _gif_sub_block_payload(ext, 14)
        return app_id + (unpacked if unpacked is not None else ext[14:])
    if label == 0xFE:
        unpacked = _gif_sub_block_payload(ext, 2)
        return unpacked if unpacked is not None else ext[2:]
    return b""


def _gif_late_metadata(
    image_path: Path, window: int, *, max_total: int = 4 * 1024 * 1024, strict: bool = False
) -> bytes:
    """Payloads of GIF comment and non-playback application extensions at or past ``window``."""
    out = bytearray()
    try:
        with open(image_path, "rb") as f:
            header = f.read(13)
            if len(header) < 13 or header[:6] not in (b"GIF87a", b"GIF89a"):
                return b""
            f.seek(0, 2)
            file_size = f.tell()
            packed = header[10]
            pos = 13 + (3 * (2 ** ((packed & 0x07) + 1)) if packed & 0x80 else 0)

            def skip_sub_blocks(start: int) -> int | None:
                cursor = start
                while cursor < file_size:
                    f.seek(cursor)
                    b_len = f.read(1)
                    if not b_len:
                        return None
                    step = b_len[0]
                    cursor += 1 + step
                    if step == 0:
                        return cursor if cursor <= file_size else None
                return None

            while pos < file_size and len(out) < max_total:
                f.seek(pos)
                intro = f.read(2)
                if not intro or intro[0] == 0x3B:
                    break
                if intro[0] == 0x2C:
                    f.seek(pos)
                    desc = f.read(10)
                    if len(desc) < 10:
                        break
                    local_packed = desc[9]
                    table = 3 * (2 ** ((local_packed & 0x07) + 1)) if local_packed & 0x80 else 0
                    end = skip_sub_blocks(pos + 10 + table + 1)
                    if end is None:
                        break
                    pos = end
                    continue
                if intro[0] != 0x21 or len(intro) < 2:
                    break
                label = intro[1]
                end = skip_sub_blocks(pos + 2)
                if end is None:
                    break
                if pos >= window and label in (0xFE, 0xFF):
                    seg_len = min(end - pos, max_total - len(out))
                    f.seek(pos)
                    out += _gif_extension_metadata(f.read(seg_len))
                pos = end
    except OSError as exc:
        if strict:
            raise
        logger.debug("GIF late-metadata scan failed on %s: %s", image_path, exc)
        return b""
    return bytes(out)


def _stat_key(image_path: Path) -> tuple[str, int, int] | None:
    """Cache key identifying this file's exact CONTENT, or None when it cannot stat.

    ``(path, mtime_ns, size)`` -- size as well as mtime because an in-place rewrite
    can land inside the same mtime tick on a coarse filesystem, and this package does
    rewrite in place (``remove_ai_metadata(p, p)``, the batch output-equals-input
    case). A file it cannot stat is read uncached rather than failing.
    """
    try:
        st = image_path.stat()
    except OSError:
        return None
    return (str(image_path), st.st_mtime_ns, st.st_size)


def scan_head(image_path: Path, size: int = 1024 * 1024) -> bytes:
    """First ``size`` bytes of the file, plus the payloads of any provenance
    metadata found beyond that window: ISOBMFF ``uuid`` / ``jumb`` boxes (seeking
    past large boxes like ``mdat``) and PNG ``tEXt`` / ``iTXt`` / ``eXIf`` chunks
    (seeking past ``IDAT``).

    Decoder-visible text is appended regardless of file size: even a complete
    raw buffer cannot expose a compressed PNG ``zTXt`` packet without inflation.
    The decoder also reaches chunks past the window in containers with no
    late-chunk reader here.

    This is the shared input for every C2PA / AIGC / IPTC byte scan. The
    extensions catch a manifest or XMP packet placed AFTER the media data -- a
    non-faststart MP4 manifest, or a PNG XMP packet appended after the pixels --
    which a fixed first-MB read would miss.

    The result is memoized per (path, size, mtime): one ``identify``/``get_ai_metadata``
    call fans out to ~8 byte-scan detectors that each call this on the same file, so
    the cache turns those repeated reads into one. The mtime key invalidates the entry
    when the file changes; the small ``maxsize`` bounds memory to a few MB.
    """
    try:
        mtime = image_path.stat().st_mtime_ns
    except OSError:
        # No stat (e.g. a pipe, or a race): read uncached rather than fail.
        return _scan_head_impl(image_path, size)
    return _scan_head_cached(str(image_path), size, mtime)


@functools.lru_cache(maxsize=8)
def _scan_head_cached(path_str: str, size: int, _mtime_ns: int) -> bytes:
    """Cache shim: ``_mtime_ns`` is part of the key only (invalidates on change)."""
    from pathlib import Path as _Path

    return _scan_head_impl(_Path(path_str), size)


def _scan_head_impl(image_path: Path, size: int) -> bytes:
    with open(image_path, "rb") as f:
        head = f.read(size)
    # Lazy import: isobmff imports this module's constants at top level.
    from remove_ai_watermarks._internal import isobmff

    if isobmff.is_isobmff(head):
        region = isobmff.scan_c2pa_region(image_path)
        if region:
            head += region
    elif head[:8] == PNG_SIGNATURE and len(head) == size:
        # len(head) == size means the file is at least `size` bytes, so metadata
        # chunks may lie beyond the window; otherwise the whole PNG is in `head`.
        head += _png_late_metadata(image_path, size)
    elif head[:4] == b"RIFF" and head[8:12] in _RIFF_LATE_SCAN_FORMS and len(head) == size:
        head += _riff_late_metadata(image_path, size)
    elif head[:6] in (b"GIF87a", b"GIF89a"):
        # Unpack all GIF metadata extensions (window=0) so tokens split across
        # 255-byte sub-block boundaries inside the head are contiguous too.
        head += _gif_late_metadata(image_path, 0)
    elif head[:4] == b"\x1aE\xdf\xa3":
        from remove_ai_watermarks._internal.ebml import c2pa_attachment_payloads

        for blob in c2pa_attachment_payloads(image_path):
            head += blob
    head += _decoder_visible_text(image_path, head)
    return head


# Text values the image decoder can reach that a raw byte read cannot. Bounded: a
# packet larger than this is not a provenance label.
_DECODED_TEXT_LIMIT = 512 * 1024
# Decoder values that are binary payloads with their own readers, not metadata text.
# An ICC profile is color data and can run to hundreds of kilobytes; appending it
# would bloat the buffer every later detector re-scans, for no signal.
_DECODER_BINARY_KEYS = frozenset({"icc_profile"})


def _decoder_visible_text(image_path: Path, head: bytes) -> bytes:
    """Metadata text PIL can decode but the raw window does not contain.

    This is the last of two layers, not the first. Metadata placed BEYOND the window
    is the structural readers' job (``_png_late_metadata``, ``_riff_late_metadata``,
    the ISOBMFF box walk), and they work on a file no decoder can open. What is left
    for this one is metadata the bytes do not spell at all:

    * COMPRESSED -- a PNG ``zTXt`` chunk is zlib-deflated, so an XMP packet carrying
      a TC260 AIGC label is unreadable as bytes while PIL inflates it on open.

    It stays container-agnostic on purpose: it is the net under a placement no
    structural reader here knows about yet.

    Only text ALREADY MISSING from ``head`` is appended, so the common case adds
    nothing and no detector sees a value twice. Complete small buffers still need
    this step because compressed metadata does not contain its decoded text.
    """
    try:
        from PIL import Image

        with Image.open(image_path) as img:
            items = [(str(key), value) for key, value in img.info.items() if key not in _DECODER_BINARY_KEYS]
    except Exception as exc:  # a container PIL cannot open: the raw scan stands alone
        logger.debug("decoder-visible text unavailable for %s: %s", image_path, exc)
        return b""

    out = bytearray()
    for key, value in items:
        if key.strip().casefold() == "raw profile type app11" and isinstance(value, str):
            from remove_ai_watermarks._internal.c2pa import raw_app11_jumbf_bytes

            if jumbf := raw_app11_jumbf_bytes(value):
                out += b"\x00" + jumbf
                continue
        if isinstance(value, str):
            encoded = value.encode("utf-8", "replace")
        elif isinstance(value, bytes):
            encoded = value
        else:
            continue
        if len(encoded) > _DECODED_TEXT_LIMIT or not encoded or encoded in head:
            continue
        out += b"\x00" + encoded
    return bytes(out)


def has_ai_metadata(image_path: Path) -> bool:
    """Check supported image, video, or audio containers for AI metadata.

    Args:
        image_path: Path to the media file.

    Returns:
        True if AI metadata is detected.
    """
    if image_path.suffix.lower() == ".svg":
        from remove_ai_watermarks.text import identify_text

        try:
            return identify_text(image_path).has_ai_metadata
        except (OSError, UnicodeDecodeError):
            return False

    from PIL import Image

    from remove_ai_watermarks._internal.audio_creation import audio_creation_tool

    if audio_creation_tool(image_path) is not None:
        return True

    # PIL may not handle AVIF/HEIF/JPEG-XL without the optional plugins, and a
    # third-party plugin autoload can raise a non-OSError (e.g. ModuleNotFoundError),
    # so any open failure falls through to the binary scan.
    exif_candidates: list[str] = []
    try:
        with Image.open(image_path) as img:
            for key in img.info:
                if isinstance(key, str) and _is_ai_key(key):
                    return True
            exif_bytes = exif_bytes_from_image(img)
            exif_candidates = _exif_generator_candidates(img.info, exif_bytes)
        if exif_bytes and any(_app_metadata_evidence(exif_bytes)):
            return True
    except Exception as exc:
        logger.debug("PIL could not open %s for metadata scan: %s", image_path, exc)

    # Check C2PA — via the official c2pa-python reader first (spec-tracking, every
    # container it supports), then a binary scan that also catches AVIF/HEIF/JPEG-XL
    # containers and synthetic/partial blobs the validator rejects.
    from remove_ai_watermarks._internal.c2pa import read_manifest_store_json

    if read_manifest_store_json(image_path) is not None:
        return True

    # Binary scan covers C2PA (PNG caBX, JPEG APP11, AVIF/HEIF/JXL uuid boxes)
    # and IPTC AI markers in XMP. First 512KB (plus late ISOBMFF provenance boxes).
    data = scan_head(image_path, _QUICK_SCAN_BYTES)
    if c2pa_marker_in(data):
        return True
    if any(marker in data for marker in AIGC_MARKERS):
        return True
    if any(marker in data for marker in IPTC_AI_MARKERS):
        return True
    # IPTC 2025.1 AI-disclosure XMP properties (their presence flags AI content).
    if any(marker in data for marker in IPTC_AI_FIELD_MARKERS):
        return True
    if any(_app_metadata_evidence(data)):
        return True
    # China TC260 AIGC label as a PNG text chunk (the byte scan above catches
    # only the XMP form; the raw-JSON tEXt chunk needs the PIL-based parse).
    if aigc_label(image_path) is not None:
        return True
    # Higgsfield job marker (hf-job-id PNG text chunk).
    if huggingface_job(image_path):
        return True
    from remove_ai_watermarks._internal.ebml import EBML_MAGIC, c2pa_attachment_payloads, scan_ebml_av1_ai_obus
    from remove_ai_watermarks._internal.isobmff import ai_metadata_tags, is_isobmff, scan_isobmff_video_sei

    if is_isobmff(data):
        if ai_metadata_tags(image_path):
            return True
        sei_quick = scan_isobmff_video_sei(image_path, stop_on_first_kling=True)
        if sei_quick.kling_tag_offsets or sei_quick.ai_sei_spans or sei_quick.av1_obu_patches:
            return True
    elif data[:4] == EBML_MAGIC and (
        c2pa_attachment_payloads(image_path) or scan_ebml_av1_ai_obus(image_path, stop_on_first=True)
    ):
        return True
    if image_path.suffix.lower() not in _NON_IMAGE_MEDIA_EXTS:
        head_full = scan_head(image_path)
        if generator_from_metadata(exif_candidates, head_full) is not None:
            return True
    # xAI / Grok signature + UUID pair, including container-native transcodes.
    return xai_signature(image_path)


def aigc_label_from_metadata(data: bytes, candidates: tuple[str, ...] = ()) -> dict[str, str] | None:
    """Parse a China TC260 AI-labeling block from already collected metadata."""
    import html
    import json
    from typing import cast

    def _parse(text: str, *, require_tc260_field: bool) -> dict[str, str] | None:
        if require_tc260_field:
            return parse_tc260_aigc_json(text.encode("utf-8"))
        try:
            parsed = json.loads(text)
        except ValueError:
            return None
        if not isinstance(parsed, dict):
            return None
        return _tc260_fields(cast("dict[object, object]", parsed))

    for candidate in candidates:
        if result := _parse(candidate, require_tc260_field=True):
            return result

    match = re.search(
        rb'<TC260:AIGC>(.*?)</TC260:AIGC>|TC260:AIGC\s*=\s*"(.*?)"',
        data,
        re.DOTALL,
    )
    if match:
        body = match.group(1) if match.group(1) is not None else match.group(2)
        return _parse(html.unescape(body.decode("utf-8", "replace")), require_tc260_field=False)

    text = data.decode("latin-1")
    for needle in ('"AIGC"', "AIGC{"):
        start = text.find(needle)
        if start == -1:
            continue
        brace = text.find("{", start)
        if brace == -1:
            continue
        try:
            _, end = json.JSONDecoder().raw_decode(text, brace)
        except ValueError:
            continue
        if result := _parse(text[brace:end], require_tc260_field=True):
            return result
    # Audio placements from TC260-PG-202510A (2025-08): a RIFF chunk with id ``AIGC``
    # (WAV; 4-byte length before the JSON), an ID3v2 ``TXXX`` frame whose
    # description is ``AIGC`` (MP3; NUL before the UTF-8 value), and a Vorbis
    # comment ``AIGC=`` (OGG, Opus, FLAC). The JSON must still carry a TC260 field.
    for match in _AUDIO_AIGC_PREFIX.finditer(text):
        brace = match.end()
        try:
            _, end = json.JSONDecoder().raw_decode(text, brace)
        except ValueError:
            continue
        if result := _parse(text[brace:end].encode("latin-1").decode("utf-8", "replace"), require_tc260_field=True):
            return result
    return None


_AUDIO_AIGC_PREFIX = re.compile(r"AIGC(?:=|\x00|[\x00-\xff]{4})(?=\{)")


def _aigc_label_impl(image_path: Path) -> dict[str, str] | None:
    """Parse a China TC260 AI-labeling block, if present.

    Supported serializations are:

    - a PNG ``tEXt``/``iTXt`` chunk keyed ``AIGC`` carrying the raw JSON object
      (as written by Doubao / ByteDance), read via PIL;
    - a native MP4/MOV ``AIGC`` key in ``moov.udta.meta.keys`` whose matching
      ``ilst`` item carries the raw JSON object;
    - a native MKV/WebM ``AIGC`` simple tag carrying the raw JSON object;
    - a native AVI ``LIST/INFO/AIGC`` chunk or FLV
      ``script.onMetaData.AIGC`` string carrying the raw JSON object;
    - an XMP ``<TC260:AIGC>{...}</TC260:AIGC>`` block (HTML-entity encoded text),
      found by a container-agnostic raw-byte scan (PNG/JPEG/WebP alike); and
    - a raw-JSON ``{"AIGC":{...}}`` block with no namespace, as embedded in JPEG
      EXIF (UserComment) by some China-served generators, brace-matched from the
      scan head; and
    - a bare ``AIGC{...}`` blob (the label glued straight to its JSON, no
      ``"AIGC":`` key wrapper) embedded in a JPEG APP segment near the JFIF
      header by some China-served generators.

    Returns the decoded JSON (e.g. ``{"Label": "1", "ContentProducer": ...}``)
    or None. The generic forms (the PNG-chunk key ``AIGC``, the bare
    ``{"AIGC":...}`` object, and the bare ``AIGC{...}`` blob) are accepted only
    if they carry at least one known TC260 field (``TC260_AIGC_FIELDS``); the
    namespaced XMP element is unambiguous, so any JSON object is accepted.
    """
    try:
        from PIL import Image

        with Image.open(image_path) as img:
            value = img.info.get("AIGC")
    except Exception as exc:
        logger.debug("PIL could not open %s for AIGC chunk scan: %s", image_path, exc)
        value = None

    if isinstance(value, str) and (result := aigc_label_from_metadata(b"", (value,))):
        return result

    # Native container TC260 metadata. Every reader walks its own container structure
    # and skips media payloads instead of relying on a raw substring that could collide
    # inside compressed video, and every one of them SELF-GATES on its magic bytes --
    # returning () after a 4-12 byte read on anything else. So the route is content, not
    # extension: a correctly formatted AVI or FLV served under the wrong suffix used to
    # be missed, which contradicts this module's own rule elsewhere ("route on the
    # actual content format, not the extension").
    for reader in _tc260_container_readers():
        candidates = tuple(payload.decode("utf-8", "replace") for payload in reader(image_path))
        if result := aigc_label_from_metadata(b"", candidates):
            return result

    data = scan_head(image_path)
    return aigc_label_from_metadata(data)


def _tc260_container_readers() -> tuple[Callable[[Path], tuple[bytes, ...]], ...]:
    """The native-container TC260 readers, most common first.

    Static imports rather than ``importlib``: this module carries no pyright pragma, so
    a dynamically resolved callable would be ``Any`` and fail the strict gate. They stay
    function-local because ``isobmff`` imports this module's constants at import time.

    * MP4/MOV -- the ``AIGC`` key in ``moov.udta.meta.keys`` points at raw JSON in
      ``ilst``; the bounded box walker finds a tail ``moov`` after a large ``mdat``
      without loading the media payload.
    * MKV/WebM -- ``Segment.Tags.Tag.SimpleTag`` carries ``TagName=AIGC``.
    * AVI -- a ``LIST/INFO/AIGC`` chunk.
    * FLV -- ``script.onMetaData.AIGC``.
    """
    from remove_ai_watermarks._internal.ebml import tc260_aigc_payloads as ebml_payloads
    from remove_ai_watermarks._internal.flv import tc260_aigc_payloads as flv_payloads
    from remove_ai_watermarks._internal.isobmff import tc260_aigc_payloads as isobmff_payloads
    from remove_ai_watermarks._internal.riff import tc260_aigc_payloads as riff_payloads

    return (isobmff_payloads, ebml_payloads, riff_payloads, flv_payloads)


# C2PA "Durable Content Credentials" manifest repositories (C2PA 2.4). When the
# embedded manifest is stripped, an XMP ``dcterms:provenance`` URL can still point
# at the vendor's cloud manifest store, from which the credentials are recoverable
# server-side via the file's soft binding. Host -> vendor label. Verified on real
# files: Adobe's Content Authenticity cloud store.
_C2PA_MANIFEST_REPOSITORIES: tuple[tuple[bytes, str], ...] = (
    (b"cai-manifests.adobe.com", "Adobe Content Authenticity"),
)


def c2pa_cloud_manifest_in(data: bytes) -> str | None:
    """Return a C2PA cloud-manifest vendor label if ``data`` carries an XMP
    ``dcterms:provenance`` pointer to a known manifest repository, else None.

    The shared byte-scan (mirroring ``soft_binding_vendors_in``), so a caller that
    already holds the scan head (``identify``) reuses it instead of re-reading.
    """
    if b"dcterms:provenance" not in data:
        return None
    for host, vendor in _C2PA_MANIFEST_REPOSITORIES:
        if host in data:
            return vendor
    return None


def c2pa_cloud_manifest(image_path: Path) -> str | None:
    """Return a C2PA cloud-manifest vendor label if the file carries only an XMP
    ``dcterms:provenance`` pointer to a manifest repository (C2PA 2.4 Durable
    Content Credentials), else None.

    This fires on the laundering case where the *embedded* manifest was stripped
    but the XMP cloud reference survives, so the Content Credentials remain
    recoverable server-side. It is provenance, NOT an AI assertion: the cloud
    manifest can describe a human edit as easily as an AI generation, and reading
    its contents needs a network fetch we do not do. ``identify`` surfaces it as a
    provenance signal without setting ``is_ai_generated``.
    """
    return c2pa_cloud_manifest_in(scan_head(image_path, _QUICK_SCAN_BYTES))


def _huggingface_job_impl(image_path: Path) -> str | None:
    """Return the Higgsfield job id if the image carries an ``hf-job-id`` PNG
    text chunk, else None.

    Higgsfield (higgsfield.ai) writes an ``hf-job-id`` ``tEXt`` chunk holding the
    job UUID into the PNGs it serves, for its own Soul models and for hosted
    third-party models alike (23 of 26 PNG captures across 27 image models,
    2026-09-24; Soul v1, Soul Cinema and Wan 2.2 arrived without it). The name is
    kept from an earlier reading as Hugging Face: no Hugging Face source documents
    the chunk. It identifies the hosting job, not a model -- a medium-confidence
    AI signal, not proof of AI pixels on its own.
    """
    try:
        from PIL import Image

        with Image.open(image_path) as img:
            value = img.info.get(_HF_JOB_KEY)
    except Exception as exc:
        logger.debug("PIL could not open %s for hf-job-id scan: %s", image_path, exc)
        return None
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


# Samsung Galaxy AI editing marker. Galaxy AI tools (Generative Edit, Sketch to
# Image, Portrait Studio, Drawing Assist, ...) record their re-edit data as a
# proprietary ``PhotoEditor_Re_Edit_Data`` JSON that carries a ``genAIType``
# field; a non-zero value flags that a generative-AI tool produced or altered
# the pixels. The field is undocumented by Samsung (verified 2026-05-29: absent
# from the C2PA spec and Samsung's public docs/forums), so detection is
# empirical -- on real Galaxy S23/S24/S25 files it co-occurs with the C2PA
# ``trainedAlgorithmicMedia`` source type (3/3 of the verified files that record
# that type), and on a Galaxy S24 sample it is the *only* AI marker (the C2PA
# source type was absent there). Medium confidence: it signals Galaxy AI editing
# without proving the whole image is AI-generated. Scoped to the Samsung editor
# container to avoid matching a stray ``genAIType`` token elsewhere.
_SAMSUNG_GENAI_RE = re.compile(rb'genAIType"\s*:\s*(-?\d+)')
_SAMSUNG_EDITOR_MARKER = b"PhotoEditor_Re_Edit_Data"


def _read_file_tail(image_path: Path, size: int, *, strict: bool = False) -> bytes:
    """Read the last ``size`` bytes; optionally propagate I/O failures."""
    try:
        file_size = image_path.stat().st_size
        with open(image_path, "rb") as f:
            if file_size > size:
                f.seek(file_size - size)
            return f.read()
    except OSError:
        if strict:
            raise
        return b""


def samsung_genai_in(data: bytes) -> int | None:
    """Return Samsung's non-zero ``genAIType`` from collected metadata bytes."""
    if _SAMSUNG_EDITOR_MARKER not in data:
        return None
    match = _SAMSUNG_GENAI_RE.search(data)
    if match is None:
        return None
    return int(match.group(1)) or None


def _samsung_genai_impl(image_path: Path) -> int | None:
    """Return Samsung's non-zero ``genAIType`` value if the image carries the
    Galaxy AI editing marker, else None.

    See the module note above ``_SAMSUNG_GENAI_RE``: detection is empirical and
    gated on the ``PhotoEditor_Re_Edit_Data`` container so an incidental
    ``genAIType`` token cannot false-positive. Galaxy AI appends the marker as a
    trailer AFTER the JPEG EOI, so on a multi-MB phone photo it sits past the quick-
    scan window; when the head misses it, also read the file tail (else detection
    and removal disagree -- the strip reads the whole file and would drop a marker
    detection never reported).
    """
    data = scan_head(image_path, _QUICK_SCAN_BYTES)
    if _SAMSUNG_EDITOR_MARKER not in data:
        # The marker is a post-EOI trailer, so only a file LARGER than the quick-scan
        # window can hide it past the head (`scan_head` already read a smaller file
        # whole). Gate the extra tail read on that — `samsung_genai` is on the identify
        # hot path, so a redundant 512 KB re-read per small image is not free.
        try:
            oversize = image_path.stat().st_size > _QUICK_SCAN_BYTES
        except OSError:
            oversize = False
        if oversize:
            data = _read_file_tail(image_path, _QUICK_SCAN_BYTES)
    return samsung_genai_in(data)


_CLI_FLAG_GARBAGE_RE = re.compile(r"^-[A-Za-z0-9_:-]+=")
_CANVA_XMP_AIGC_RE = re.compile(
    r'ContainsAiGeneratedContent(?::ContainsAiGeneratedContent)?\s*=\s*["\'](?:Yes|True)["\']',
    re.IGNORECASE,
)
_META_XMP_PUBLISHER_RE = re.compile(r"<dc:publisher>\s*<rdf:(?:Bag|Seq)>\s*<rdf:li>\s*Meta\s*</rdf:li>")
_XMP_IPTC_SOURCE_TYPE_RE = re.compile(
    rb"DigitalSourceType(?:\s*=\s*[\"']|\s*>)[^<\"']*?"
    rb"(compositeWithTrainedAlgorithmicMedia|trainedAlgorithmicMedia|compositeSynthetic)",
    re.IGNORECASE,
)


def iptc_ai_system_in(data: bytes) -> str | None:
    """Return an IPTC 2025.1 AI-disclosure note from collected metadata bytes."""
    if not any(marker in data for marker in IPTC_AI_FIELD_MARKERS):
        return None
    match = re.search(rb"AISystemUsed[=:\s]*[\"'>]\s*([^<\"']{1,120})", data)
    if match and (value := match.group(1).decode("utf-8", "replace").strip()) and not _CLI_FLAG_GARBAGE_RE.match(value):
        return value
    return "fields present"


def _iptc_ai_system_impl(image_path: Path) -> str | None:
    """Return an IPTC 2025.1 AI-disclosure note if the file carries those XMP
    properties, else None.

    IPTC Photo Metadata 2025.1 added ``Iptc4xmpExt`` AI-disclosure properties
    (see ``IPTC_AI_FIELD_MARKERS``); their presence alone flags AI content, and
    ``AISystemUsed`` names the generator. Returns the ``AISystemUsed`` value when
    extractable, otherwise the literal ``"fields present"``. Container-agnostic
    raw-byte scan; handles both XMP element and attribute serializations.
    """
    return iptc_ai_system_in(scan_head(image_path))


def synthid_source(image_path: Path, *, c2pa_info: dict[str, Any] | None = None) -> str | None:
    """Return the vendor name(s) when provenance establishes SynthID.

    This is provenance-based, not a local pixel decode. Google states that all
    media generated by its tools carries SynthID, so Google AI C2PA establishes
    the mark, except for YouTube re-encodes, which need a recorded SynthID
    action. OpenAI C2PA existed before OpenAI adopted SynthID, so OpenAI also
    requires the explicit ``c2pa.watermarked.*`` action used by current manifests.
    Adobe Firefly and Microsoft sign C2PA but do not use SynthID, so they return
    None.

    The evidence is readable only while the C2PA manifest is intact. Absence is
    not proof: C2PA can be stripped while the pixel watermark survives. This
    metadata helper does not call the separate, geometry-limited local carrier
    detector.

    Args:
        image_path: Path to the image (PNG, JPEG, WebP, or ISOBMFF container).
        c2pa_info: Already extracted normalized C2PA info, for callers that also need
            another claim from the same manifest.

    Returns:
        Comma-joined vendor name(s) (e.g. ``"OpenAI"``) or None.
    """
    from remove_ai_watermarks._internal.c2pa import (
        c2pa_info_has_invalid_credential,
        extract_c2pa_info,
        soft_binding_registry_entries_in,
        synthid_evidence_vendors_in,
    )

    # Prefer the official reader's structured result. A failed asset binding or
    # signature cannot establish the claim, and the raw fallback below must not
    # resurrect it from the same damaged manifest bytes.
    c2pa = extract_c2pa_info(image_path) if c2pa_info is None else c2pa_info
    if c2pa_info_has_invalid_credential(c2pa):
        return None
    vendors = c2pa.get("synthid_vendors")
    if vendors:
        return ", ".join(vendors)
    # A manifest the reader decoded has already been judged on its identity strings;
    # a raw byte scan would re-read vendor names from ingredients and agents.
    if c2pa.get("c2pa_validation_source") == "reader":
        return None
    soft_binding_algorithm = c2pa.get("soft_binding_algorithm")
    if soft_binding_algorithm:
        entries = soft_binding_registry_entries_in(str(soft_binding_algorithm).encode())
        if any(entry.kind == "watermark" for entry in entries) or not entries:
            return None

    # Non-PNG containers (JPEG APP11, WebP, AVIF/HEIF/JXL uuid box) keep the
    # C2PA manifest where the PNG parser can't reach it. Binary-scan for the
    # same signal: a C2PA manifest from a SynthID-using issuer on AI content.
    data = scan_head(image_path)
    has_c2pa = c2pa_marker_in(data)
    # Matches both "trainedAlgorithmicMedia" and "compositeWithTrainedAlgorithmicMedia".
    ai_source = b"trainedAlgorithmicMedia" in data or b"TrainedAlgorithmicMedia" in data
    if not (has_c2pa and ai_source):
        return None
    # A declared watermark blocks a second, generic watermark attribution. A
    # content fingerprint does not suppress independent SynthID evidence.
    if any(entry.kind == "watermark" for entry in soft_binding_registry_entries_in(data)):
        return None
    matched = synthid_evidence_vendors_in(data)
    return ", ".join(matched) if matched else None


_XMP_GENERATOR_RE = re.compile(rb"(?:CreatorTool|photoshop:Credit)[>\"'=\s]{1,4}([^<\"']{1,80})")


_USER_COMMENT_STR_PREFIXES: tuple[str, ...] = (
    "ASCII\x00\x00\x00",
    "JIS\x00\x00\x00\x00\x00",
    "\x00\x00\x00\x00\x00\x00\x00\x00",
)


def _strip_user_comment_prefix(value: str) -> str:
    """Strip EXIF 2.3 UserComment character-code prefixes and NUL padding."""
    if value.startswith(_USER_COMMENT_STR_PREFIXES):
        return value[8:].strip("\x00 \t\r\n")
    if value.startswith("UNICODE\x00"):
        return _decode_exif_user_comment(value.encode("latin1", "ignore"))
    return value.strip("\x00 \t\r\n")


def _decode_exif_user_comment(raw: bytes) -> str:
    """Decode an EXIF UserComment byte buffer respecting its 8-byte character-code header."""
    if raw.startswith((b"ASCII\x00\x00\x00", b"JIS\x00\x00\x00\x00\x00", b"\x00" * 8)):
        return raw[8:].rstrip(b"\x00").decode("utf-8", "replace").strip()
    if raw.startswith(b"UNICODE\x00"):
        body = raw[8:]
        if body.startswith((b"\xff\xfe", b"\xfe\xff")):
            return body.decode("utf-16", "replace").strip("\x00 \t\r\n")
        enc = "utf-16-be" if len(body) >= 2 and body[0] == 0 and body[1] != 0 else "utf-16-le"
        return body.decode(enc, "replace").strip("\x00 \t\r\n")
    return raw.rstrip(b"\x00").decode("latin1", "replace").strip()


def generator_from_metadata(candidates: Iterable[str], scan: bytes = b"") -> str | None:
    """Return a known AI generator from collected EXIF, PNG, or XMP values."""
    from remove_ai_watermarks._internal.constants import AI_GENERATOR_TOKENS

    if scan and (app_generator := app_generator_from_metadata(scan)):
        return app_generator

    xmp_generators = (match.group(1).decode("latin1", "replace") for match in _XMP_GENERATOR_RE.finditer(scan))
    for value in itertools.chain(candidates, xmp_generators):
        cleaned = _strip_user_comment_prefix(value)
        if not cleaned:
            continue
        if app_generator := app_generator_from_metadata(cleaned):
            return app_generator
        # Some camera exports prefix JSON with bare ASCII, without EXIF NUL padding.
        if cleaned.startswith("ASCII{"):
            cleaned = cleaned[5:]
        if structured_generator := _structured_generator_from_metadata(cleaned):
            return structured_generator
        if cleaned.startswith(("{", "[")):
            continue
        if len(cleaned) <= 200 and "\n" not in cleaned:
            cleaned_lower = cleaned.lower()
            if any(token in cleaned_lower for token in AI_GENERATOR_TOKENS):
                return cleaned
    return None


def _structured_generator_from_metadata(value: str) -> str | None:
    """Extract a bounded generator name without returning its surrounding JSON."""
    if len(value) > MAX_TC260_VALUE_BYTES + 16:
        return None
    cleaned = _strip_user_comment_prefix(value)
    if len(cleaned) > MAX_TC260_VALUE_BYTES or not cleaned.startswith("{"):
        return None
    try:
        parsed = json.loads(cleaned)
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    parsed_dict = cast("dict[object, object]", parsed)
    if isinstance(parsed_dict.get("mflux_version"), str):
        raw_model = parsed_dict.get("model")
        model = raw_model.strip() if isinstance(raw_model, str) else ""
        if model and len(model) <= 200 and "\x00" not in model:
            return f"mflux ({model})"
        return "mflux"
    from remove_ai_watermarks._internal.constants import AI_GENERATOR_TOKENS

    generator = parsed_dict.get("Generator")
    if isinstance(generator, str):
        generator = generator.strip()
        if generator.lower() in AI_GENERATOR_TOKENS:
            return generator
    generation_params = parsed_dict.get("generationParams")
    if not isinstance(generation_params, dict):
        return None
    model_name = cast("dict[object, object]", generation_params).get("modelName")
    if not isinstance(model_name, str) or not model_name.strip() or len(model_name) > 200:
        return None
    normalized = model_name.strip()
    return normalized if any(token in normalized.lower() for token in AI_GENERATOR_TOKENS) else None


def exif_bytes_from_image(image: Any) -> bytes | None:
    """Return EXIF bytes from either a normal EXIF field or a decoded raw profile."""
    value = image.info.get("exif")
    if isinstance(value, bytes) and value:
        return value
    with contextlib.suppress(Exception):
        exif = image.getexif()
        if exif:
            return exif.tobytes()
    return None


_APP_PROVENANCE_PRODUCTS: dict[str, str] = {
    "doubao": "ByteDance Doubao",
    "xinghui": "ByteDance Xinghui",
    "dreamina": "ByteDance Dreamina",
    "dreamina_oversea": "ByteDance Dreamina",
}
_APP_PRODUCT_RE = re.compile(r'"product"\s*:\s*"([a-z0-9_]+)"', re.IGNORECASE)
_APP_EXPORT_TYPE_RE = re.compile(r'"exportType"\s*:\s*"([a-z0-9_]+)"', re.IGNORECASE)
_APP_AIGC_LABEL_RE = re.compile(r'"aigc_label_type"\s*:\s*[12](?=\s*[,}])', re.IGNORECASE)
_APP_AIGC_TYPE_RE = re.compile(r'"aigc_type"\s*:\s*1(?=\s*[,}])', re.IGNORECASE)


def _capcut_flag_re(names: str) -> re.Pattern[str]:
    return re.compile(rf'"(?:{names})"\s*:\s*(?:1|"1"|true)(?=\s*[,}}])', re.IGNORECASE)


_CAPCUT_VISUAL_AI_FLAG_RE = _capcut_flag_re("is_aimusic_mv|is_use_ai_image_generation|is_use_ai_video_generation")
# AI sound or words over footage that may be camera-shot: an AI disclosure, but no
# evidence that the pixels were generated.
_CAPCUT_NONVISUAL_AI_FLAG_RE = _capcut_flag_re(
    "is_ai_lyric|is_use_aimusic_bgm|is_use_aimusic_vocal|is_use_jichuang_mode_in_ai_writer|is_use_voice_clone"
)
CAPCUT_NONVISUAL_SUFFIX = " audio/text tools only"


_APP_METADATA_BYTES_HINT_RE = re.compile(
    rb"product|aigc_info|ContainsAiGeneratedContent|dc:publisher",
    re.IGNORECASE,
)


def _normalized_app_metadata(value: object) -> str:
    if isinstance(value, bytes):
        if not value or _APP_METADATA_BYTES_HINT_RE.search(value) is None:
            return ""
        text = value.decode("latin-1", "ignore")
    elif isinstance(value, str):
        if not value:
            return ""
        text = value
    else:
        return ""
    return text.replace('\\"', '"')


def _app_metadata_evidence(value: object) -> tuple[str | None, str | None]:
    """Return removable product provenance and stronger AI-origin evidence."""
    normalized = _normalized_app_metadata(value)
    if not normalized:
        return None, None
    products = tuple(match.group(1).lower() for match in _APP_PRODUCT_RE.finditer(normalized))
    provenance = next(
        (_APP_PROVENANCE_PRODUCTS[product] for product in products if product in _APP_PROVENANCE_PRODUCTS), None
    )
    export_types = {match.group(1).lower() for match in _APP_EXPORT_TYPE_RE.finditer(normalized)}

    generator = None
    is_capcut = not set(products).isdisjoint({"vicut", "lv"})
    if set(products).intersection({"dreamina", "dreamina_oversea"}) and "generation" in export_types:
        generator = "ByteDance Dreamina"
    elif is_capcut and _CAPCUT_VISUAL_AI_FLAG_RE.search(normalized):
        generator = "ByteDance CapCut AI"
    elif is_capcut and _CAPCUT_NONVISUAL_AI_FLAG_RE.search(normalized):
        generator = f"ByteDance CapCut AI{CAPCUT_NONVISUAL_SUFFIX}"
    elif '"aigc_info"' in normalized.lower():
        if "aweme" in products and _APP_AIGC_TYPE_RE.search(normalized):
            generator = "ByteDance Aweme AI"
        elif _APP_AIGC_LABEL_RE.search(normalized):
            generator = "Embedded app AIGC disclosure"
    elif "ContainsAiGeneratedContent" in normalized and _CANVA_XMP_AIGC_RE.search(normalized):
        generator = "Canva"
    elif (
        "dc:publisher" in normalized
        and _META_XMP_PUBLISHER_RE.search(normalized)
        and any(
            marker in normalized
            for marker in ("trainedAlgorithmicMedia", "compositeWithTrainedAlgorithmicMedia", "compositeSynthetic")
        )
    ):
        generator = "Meta AI"
    return provenance, generator


def app_provenance_from_metadata(value: str | bytes) -> str | None:
    """Return exact AI-product provenance that is safe to scrub.

    An exporting product does not by itself prove that the pixels were generated.
    That stronger interpretation stays in :func:`app_generator_from_metadata`.
    """
    return _app_metadata_evidence(value)[0]


def app_generator_from_metadata(value: str | bytes) -> str | None:
    """Identify exact app-export AI disclosures embedded in JSON-shaped metadata.

    ByteDance-family apps write a second provenance object beside C2PA or TC260.
    Its keys are ordinary EXIF fields, so generic key matching misses it and a
    metadata-preserving JPEG scrub keeps it. Only explicit AIGC discriminators or
    a Dreamina generation export assert AI origin. Product provenance alone remains
    removable without changing the image's origin verdict.
    """
    return _app_metadata_evidence(value)[1]


def _exif_generator_candidates(info: Mapping[Any, Any], exif_bytes: bytes | None) -> list[str]:
    """Collect candidate generator strings from decoded image info and raw EXIF bytes."""
    candidates: list[str] = []
    # PNG tEXt/iTXt chunks land in img.info too (same idiom as the other
    # PNG-text readers in this module); NovelAI stamps Software/Source/Title.
    for key in ("Software", "Source", "Title", "Description"):
        value = info.get(key)
        if isinstance(value, str) and value:
            candidates.append(value)
    if exif_bytes:
        import piexif

        with contextlib.suppress(Exception):
            loaded = piexif.load(exif_bytes)
            tags = loaded.get("0th", {})
            exif_tags: dict[int, Any] = loaded.get("Exif") or {}
            # Make catches camera-style tags AI tools reuse (Ideogram writes
            # Make="Ideogram AI"); real cameras put "Apple"/"Canon" there, which
            # carry no AI token, so this stays low-false-positive.
            for ifd, tag in (
                (tags, piexif.ImageIFD.Software),
                (tags, piexif.ImageIFD.Make),
                (tags, piexif.ImageIFD.Artist),
                (tags, piexif.ImageIFD.ImageDescription),
                (exif_tags, piexif.ExifIFD.UserComment),
            ):
                if text := _exif_text(ifd, tag):
                    candidates.append(text)
    return candidates


def exif_generator(image_path: Path) -> str | None:
    """Return an AI-generator name from the EXIF ``Software`` / XMP ``CreatorTool``
    field (or a PNG text chunk), if it matches a known generator (see
    ``AI_GENERATOR_TOKENS``), else None.

    Cross-format: EXIF is read via PIL + piexif for any container PIL can open
    (JPEG/WebP/AVIF/PNG); an XMP ``CreatorTool`` raw-byte scan additionally covers
    HEIF/JPEG-XL that PIL can't open without plugins. PNG ``tEXt`` chunks are read
    too -- NovelAI stamps its generator in ``Software``/``Source``/``Title`` text
    chunks rather than EXIF. Only AI tokens match, so ordinary editors (plain
    "Adobe Photoshop", "GIMP") are not flagged.
    """
    candidates: list[str] = []

    # EXIF Software / Artist / ImageDescription (0th IFD) via PIL exif bytes,
    # plus PNG text chunks (NovelAI writes Software/Source/Title there, not EXIF).
    try:
        from PIL import Image

        with Image.open(image_path) as img:
            candidates = _exif_generator_candidates(img.info, exif_bytes_from_image(img))
    except Exception as exc:  # unopenable format / malformed EXIF
        logger.debug("EXIF generator read failed for %s: %s", image_path, exc)

    try:
        head = scan_head(image_path)
    except Exception as exc:
        logger.debug("XMP CreatorTool scan failed for %s: %s", image_path, exc)
        head = b""
    return generator_from_metadata(candidates, head)


# xAI / Grok EXIF signature scheme. A 64+ char base64 blob after "Signature:"
# is far beyond any incidental description text, and the UUID Artist makes the
# pair xAI-specific -- both required keeps the false-positive rate near zero.
_XAI_SIGNATURE_RE = re.compile(r"Signature:\s*[A-Za-z0-9+/=]{64,}")
_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE)
_RDF_DESCRIPTION_RE = re.compile(rb"<rdf:Description\b[^>]*>.*?</rdf:Description>", re.IGNORECASE | re.DOTALL)
_XMP_DESCRIPTION_RE = re.compile(
    rb"(?:<dc:description\b[^>]*>(.*?)</dc:description>|\bdc:description=[\"']([^\"']*)[\"'])",
    re.IGNORECASE | re.DOTALL,
)
_XMP_CREATOR_RE = re.compile(
    rb"(?:<dc:creator\b[^>]*>(.*?)</dc:creator>|\bdc:creator=[\"']([^\"']*)[\"'])",
    re.IGNORECASE | re.DOTALL,
)


def xai_signature_pair(description: str, artist: str) -> bool:
    """True if a description/creator pair has xAI/Grok's two value shapes."""
    return _XAI_SIGNATURE_RE.match(description) is not None and _UUID_RE.fullmatch(artist) is not None


def _decoded_xai_signature_pair(description: bytes, creator: bytes) -> bool:
    description = re.sub(rb"<[^>]+>", b"", description).strip()
    creator = re.sub(rb"<[^>]+>", b"", creator).strip()
    return xai_signature_pair(
        description.decode("utf-8", "replace").strip(),
        creator.decode("utf-8", "replace").strip(),
    )


def _xmp_xai_signature_pair(data: bytes) -> bool:
    """Match the two xAI values only inside the same RDF description."""
    for block_match in _RDF_DESCRIPTION_RE.finditer(data):
        block = block_match.group()
        descriptions = [
            next(value for value in match.groups() if value is not None)
            for match in _XMP_DESCRIPTION_RE.finditer(block)
        ]
        creators = [
            next(value for value in match.groups() if value is not None) for match in _XMP_CREATOR_RE.finditer(block)
        ]
        if any(
            _decoded_xai_signature_pair(description, creator) for description in descriptions for creator in creators
        ):
            return True
    return False


def _iptc_dataset_values(data: bytes, dataset: int) -> list[bytes]:
    """Return bounded IPTC application-record values for one dataset number."""
    values: list[bytes] = []
    marker = bytes((0x1C, 0x02, dataset))
    start = 0
    while (index := data.find(marker, start)) >= 0:
        length_start = index + len(marker)
        if length_start + 2 > len(data):
            break
        length = int.from_bytes(data[length_start : length_start + 2], "big")
        value_start = length_start + 2
        value_end = value_start + length
        if value_end <= len(data) and length <= 4096:
            values.append(data[value_start:value_end])
        start = length_start
    return values


def _iptc_xai_signature_pair(data: bytes) -> bool:
    descriptions = _iptc_dataset_values(data, 120)  # Caption-Abstract
    creators = _iptc_dataset_values(data, 80)  # By-line
    # Some metadata exports retain the field names instead of the binary dataset
    # headers. Keep that observed representation precise by anchoring each value to
    # its field label.
    descriptions += re.findall(rb"Caption-Abstract\x00([^\x00]{1,4096})", data, re.IGNORECASE)
    creators += re.findall(rb"By-line\x00([^\x00]{1,4096})", data, re.IGNORECASE)
    return any(
        _decoded_xai_signature_pair(description, creator) for description in descriptions for creator in creators
    )


def _jpeg_app_payloads(data: bytes) -> list[tuple[int, bytes]]:
    """Extract complete XMP/IPTC APP payloads from a JPEG or concatenated regions."""
    payloads: list[tuple[int, bytes]] = []
    position = 2 if data.startswith(b"\xff\xd8") else 0
    while position + 4 <= len(data):
        if data[position] != 0xFF:
            break
        marker = data[position + 1]
        if marker in (0xDA, 0xD9):  # SOS / EOI
            break
        if 0xD0 <= marker <= 0xD7 or marker == 0x01:
            position += 2
            continue
        length = int.from_bytes(data[position + 2 : position + 4], "big")
        end = position + 2 + length
        if length >= 2 and end <= len(data):
            if marker in (0xE1, 0xED):
                payloads.append((marker, data[position + 4 : end]))
            position = end
        else:
            break
    return payloads


def xai_signature_in_metadata(data: bytes) -> bool:
    """True when one metadata record carries xAI's paired provenance fields.

    Editors preserve the same two values under equivalent container-native fields:
    XMP ``dc:description``/``dc:creator`` and IPTC
    ``Caption-Abstract``/``By-line``. Values must be attached to the confirmed field
    names inside one APP segment or RDF description; an unrelated XMP UUID must not
    complete the pair.
    """
    from remove_ai_watermarks._internal.isobmff import isobmff_xai_signature_in_region

    if isobmff_xai_signature_in_region(data):
        return True
    payloads = _jpeg_app_payloads(data)
    if payloads:
        return any(
            _xmp_xai_signature_pair(payload) if marker == 0xE1 else _iptc_xai_signature_pair(payload)
            for marker, payload in payloads
        )
    return _xmp_xai_signature_pair(data) or _iptc_xai_signature_pair(data)


def _exif_text(ifd: dict[int, Any], tag: int) -> str:
    """Decode a piexif IFD byte tag to a stripped string ('' if absent)."""
    value = ifd.get(tag)
    if not isinstance(value, bytes):
        return ""
    import piexif

    if tag == piexif.ExifIFD.UserComment:
        return _decode_exif_user_comment(value)
    return value.rstrip(b"\x00").decode("latin1", "replace").strip()


def _xai_signature_impl(image_path: Path) -> bool:
    """Detect xAI / Grok's provenance signature scheme.

    Legacy Grok/Aurora downloads use a private EXIF pair: ``ImageDescription`` =
    ``"Signature: <base64>"`` together with ``Artist`` = the image UUID. Metadata-
    preserving editors can move that exact pair into XMP, PNG text, or IPTC fields.
    The signature is not locally verifiable (no public key); detection keys on both
    distinctive shapes, not on the signature's validity.
    """
    decoded_pair = False
    try:
        import piexif
        from PIL import Image
        from PIL.IptcImagePlugin import getiptcinfo

        with Image.open(image_path) as img:
            exif_bytes = exif_bytes_from_image(img)
            descriptions = [img.info.get(key) for key in ("Description", "ImageDescription")]
            creators = [img.info.get(key) for key in ("Author", "Artist", "Creator")]
            decoded_pair = any(
                xai_signature_pair(description, creator)
                for description in descriptions
                if isinstance(description, str)
                for creator in creators
                if isinstance(creator, str)
            )
            if iptc := getiptcinfo(img):
                caption = iptc.get((2, 120), b"")
                byline = iptc.get((2, 80), b"")
                if isinstance(caption, bytes) and isinstance(byline, bytes):
                    decoded_pair = decoded_pair or _decoded_xai_signature_pair(caption, byline)
        if exif_bytes:
            tags = piexif.load(exif_bytes).get("0th", {})
            decoded_pair = decoded_pair or xai_signature_pair(
                _exif_text(tags, piexif.ImageIFD.ImageDescription),
                _exif_text(tags, piexif.ImageIFD.Artist),
            )
    except Exception as exc:  # unopenable format / malformed EXIF
        logger.debug("xAI-signature EXIF read failed for %s: %s", image_path, exc)
    if decoded_pair:
        return True
    try:
        return xai_signature_in_metadata(scan_head(image_path))
    except OSError as exc:
        logger.debug("xAI-signature metadata scan failed for %s: %s", image_path, exc)
        return False


def _is_aigc_exif_value(raw: object) -> bool:
    """Whether an EXIF tag value carries a China TC260 AIGC producer/service block.

    Mirrors ``aigc_label``'s EXIF path: the ``{"AIGC":{...}}`` wrapper embedded in
    ``UserComment`` / ``ImageDescription`` by China-served generators (Doubao's
    producer schema AND Tencent Cloud's service-provider schema, both keyed under
    ``TC260_AIGC_FIELDS``). Gated on both the ``AIGC`` marker and a TC260 field so a
    coincidental token cannot false-drop a genuine caption/comment. Accepts a ``str``
    too (a PNG ``tEXt``/``iTXt`` value), not only EXIF bytes.
    """
    if isinstance(raw, str):
        raw = raw.encode("latin-1", "ignore")
    if not isinstance(raw, (bytes, bytearray)):
        return False
    if b"AIGC" not in raw:
        return False
    return aigc_label_from_metadata(bytes(raw)) is not None


def _ai_exif_targets(loaded: dict[str, Any]) -> list[tuple[str, int, bytes, str]]:
    """The SINGLE AI-EXIF rule set, as ``(ifd_key, tag, value_bytes, name)`` entries.

    Shared by both EXIF scrubbers so their coverage cannot drift: the JPEG-path
    :func:`_scrub_ai_exif` pops each tag, and the ISOBMFF-path
    ``isobmff.blank_ai_exif_tokens`` blanks each value's bytes in place. Covers
    (a) the xAI/Grok ``Signature:`` + UUID-``Artist`` pair, (b) any ``Software`` /
    ``Make`` / ``Artist`` / ``ImageDescription`` tag carrying an ``AI_GENERATOR_TOKENS``
    token, and (c) the China TC260 ``{"AIGC":{...}}`` block in ``ImageDescription``
    (0th) or ``UserComment`` (Exif). De-duplicated by ``(ifd_key, tag)`` so a value
    flagged by two rules is removed and named once. Mirrors the detection in
    ``xai_signature`` / ``exif_generator`` / ``aigc_label``; adding a new AI EXIF
    placement here reaches BOTH containers.
    """
    import piexif

    from remove_ai_watermarks._internal.constants import AI_GENERATOR_TOKENS

    ifd0: dict[int, Any] = loaded.get("0th") or {}
    ifde: dict[int, Any] = loaded.get("Exif") or {}
    seen: set[tuple[str, int]] = set()
    targets: list[tuple[str, int, bytes, str]] = []

    def add(ifd_key: str, ifd: dict[int, Any], tag: int, name: str) -> None:
        value = ifd.get(tag)
        if isinstance(value, bytes) and (ifd_key, tag) not in seen:
            seen.add((ifd_key, tag))
            targets.append((ifd_key, tag, value, name))

    # (a) xAI / Grok: the Signature blob and the UUID Artist go together.
    if xai_signature_pair(_exif_text(ifd0, piexif.ImageIFD.ImageDescription), _exif_text(ifd0, piexif.ImageIFD.Artist)):
        add("0th", ifd0, piexif.ImageIFD.ImageDescription, "ImageDescription")
        add("0th", ifd0, piexif.ImageIFD.Artist, "Artist")
    # (b) known AI generator token or structured generator name in a text tag.
    for ifd_key, ifd, tag, name in (
        ("0th", ifd0, piexif.ImageIFD.Software, "Software"),
        ("0th", ifd0, piexif.ImageIFD.Make, "Make"),
        ("0th", ifd0, piexif.ImageIFD.Artist, "Artist"),
        ("0th", ifd0, piexif.ImageIFD.ImageDescription, "ImageDescription"),
        ("Exif", ifde, piexif.ExifIFD.UserComment, "UserComment"),
    ):
        text = _exif_text(ifd, tag)
        if not text:
            continue
        text_lower = text.lower()
        if any(token in text_lower for token in AI_GENERATOR_TOKENS) or _structured_generator_from_metadata(text):
            add(ifd_key, ifd, tag, name)
    # (c) TC260 AIGC block in ImageDescription (0th) or UserComment (Exif sub-IFD).
    if _is_aigc_exif_value(ifd0.get(piexif.ImageIFD.ImageDescription)):
        add("0th", ifd0, piexif.ImageIFD.ImageDescription, "ImageDescription")
    uc_text = _exif_text(ifde, piexif.ExifIFD.UserComment)
    if _is_aigc_exif_value(ifde.get(piexif.ExifIFD.UserComment)) or (
        uc_text and _is_aigc_exif_value(uc_text.encode("utf-8"))
    ):
        add("Exif", ifde, piexif.ExifIFD.UserComment, "UserComment")
    # (d) ByteDance-family app JSON. Exact AI-product provenance is removable even
    # when it does not by itself assert generated pixels. Ordinary Aweme/retouch/lv
    # exports remain untouched.
    if any(_app_metadata_evidence(ifd0.get(piexif.ImageIFD.ImageDescription, b""))):
        add("0th", ifd0, piexif.ImageIFD.ImageDescription, "ImageDescription")
    if any(_app_metadata_evidence(ifde.get(piexif.ExifIFD.UserComment, b""))) or (
        uc_text and any(_app_metadata_evidence(uc_text))
    ):
        add("Exif", ifde, piexif.ExifIFD.UserComment, "UserComment")

    return targets


def _scrub_ai_exif(exif_dict: dict[str, Any]) -> list[str]:
    """Delete the AI-provenance EXIF tags (`_ai_exif_targets`) from a piexif dict's
    ``0th`` / ``Exif`` IFDs in place; return the removed tag names (for logging).
    Genuine camera/editor EXIF is left intact."""
    removed: list[str] = []
    for ifd_key, tag, _value, name in _ai_exif_targets(exif_dict):
        ifd = exif_dict.get(ifd_key)
        if ifd is not None:
            ifd.pop(tag, None)
            removed.append(name)
    return removed


_C2PA_REPORT_KEYS: tuple[str, ...] = (
    "c2pa_manifest",
    "claim_generator",
    "ai_tool",
    "ai_model",
    "ai_disclosure",
    "human_oversight",
    "c2pa_spec",
    "issuer",
    "ai_issuer",
    "source_type",
    "actions",
    "synthid_watermark",
    "soft_binding",
    "soft_binding_algorithm",
    "soft_binding_value",
    "c2pa_validation_source",
    "c2pa_validation_state",
    "c2pa_integrity",
    "c2pa_signature",
    "c2pa_signer_trust",
    "c2pa_signer_validity",
)


def get_ai_metadata(image_path: Path) -> dict[str, str]:
    """Extract supported AI declarations from an image, video, or audio file.

    Args:
        image_path: Path to the media file.

    Returns:
        Dictionary of AI metadata key-value pairs.
    """
    if image_path.suffix.lower() == ".svg":
        from remove_ai_watermarks.text import identify_text

        try:
            return identify_text(image_path).metadata_markers
        except (OSError, UnicodeDecodeError):
            return {}

    from PIL import Image

    from remove_ai_watermarks._internal.c2pa import extract_c2pa_info, soft_binding_vendors_in, synthid_verdict

    result: dict[str, str] = {}
    from remove_ai_watermarks._internal.audio_creation import audio_creation_tool

    if tool := audio_creation_tool(image_path):
        result["audio_generator"] = tool

    # PIL may not open AVIF/HEIF/JPEG-XL without optional plugins (and a
    # third-party plugin autoload can raise a non-OSError); fall through to the
    # C2PA/binary path on any open failure.
    try:
        with Image.open(image_path) as img:
            for key, value in img.info.items():
                if isinstance(key, str) and _is_ai_key(key):
                    if isinstance(value, bytes):
                        result[key] = f"<binary {len(value)} bytes>"
                    elif isinstance(value, str) and len(value) > 200:
                        result[key] = value[:200] + "…"
                    else:
                        result[key] = str(value)
    except Exception as exc:
        logger.debug("PIL could not open %s for AI-metadata scan: %s", image_path, exc)

    from remove_ai_watermarks._internal.isobmff import ai_metadata_tags

    for key, value in ai_metadata_tags(image_path).items():
        result.setdefault(key, value[:200] + ("…" if len(value) > 200 else ""))

    # C2PA manifest fields from the single canonical parser (_internal/c2pa.py).
    c2pa = extract_c2pa_info(image_path)
    for key in _C2PA_REPORT_KEYS:
        if key in c2pa:
            result.setdefault(key, str(c2pa[key]))

    # Non-PNG containers (JPEG/WebP/AVIF/MP4): extract_c2pa_info is PNG-only, so
    # fall back to the format-agnostic source check for the SynthID verdict and
    # the registered soft-binding display scan.
    if "synthid_watermark" not in result and (vendor := synthid_source(image_path)):
        result.setdefault("synthid_watermark", synthid_verdict(vendor))
    if "soft_binding" not in result:
        head = scan_head(image_path)
        if vendors := soft_binding_vendors_in(head):
            result["soft_binding"] = ", ".join(vendors)
        if "soft_binding_algorithm" not in result:
            from remove_ai_watermarks._internal.c2pa import soft_binding_registry_entries_in

            if sb_entries := soft_binding_registry_entries_in(head):
                result["soft_binding_algorithm"] = ", ".join(dict.fromkeys(entry.algorithm for entry in sb_entries))

    # China TC260 AI-content label (Doubao and other China-served generators).
    if (aigc := aigc_label(image_path)) is not None:
        producer = aigc.get("ContentProducer", "")
        result["aigc_label"] = f"China AIGC label (TC260){f'; producer {producer}' if producer else ''}"
        # The structural producer beside its display rendering: a machine
        # consumer (video-visible provenance) must not parse the formatted
        # sentence above, whose wording can change without notice.
        if producer:
            result["aigc_producer"] = producer
        from remove_ai_watermarks._internal.tc260_signature import check_tc260_signature

        if signature := check_tc260_signature(aigc):
            result["aigc_signature"] = signature.describe()

    app_scan = scan_head(image_path)
    app_provenance, app_generator = _app_metadata_evidence(app_scan)
    if app_provenance:
        result.setdefault("app_provenance", f"App export provenance ({app_provenance})")
    if app_generator:
        # Consumers match the suffix at the end of the whole value.
        label = app_generator.removesuffix(CAPCUT_NONVISUAL_SUFFIX)
        result.setdefault("app_aigc", f"App AIGC disclosure ({label}){app_generator.removeprefix(label)}")

    # Kling's encoder tag, an H.264/HEVC SEI user_data_unregistered message.
    from remove_ai_watermarks._internal import isobmff

    sei_scan = (
        isobmff.scan_isobmff_video_sei(image_path, stop_on_first_kling=True)
        if isobmff.is_isobmff(app_scan[:8])
        else None
    )
    if (sei_scan is not None and sei_scan.kling_tag_offsets) or (
        (sei_scan is None or not sei_scan.has_parsed_tracks) and KLING_SEI_TAG in app_scan
    ):
        result.setdefault("kling_sei", "Kling AI encoder tag (H.264 SEI kling-ai)")
    if sei_scan is not None and sei_scan.ai_sei_spans:
        result.setdefault("ai_sei", "AI provenance payload in H.264/HEVC SEI")
    if sei_scan is not None and sei_scan.av1_obu_patches:
        result.setdefault("ai_obu", "AI provenance payload in AV1 OBU_METADATA")
    if isobmff.is_isobmff(app_scan[:8]) and re.search(rb"urn:c2pa:", app_scan, re.IGNORECASE):
        result.setdefault("c2pa_manifest", "fMP4 C2PA emsg segment provenance (urn:c2pa:)")

    from remove_ai_watermarks._internal.ebml import EBML_MAGIC, c2pa_attachment_payloads, scan_ebml_av1_ai_obus

    if app_scan[:4] == EBML_MAGIC:
        if c2pa_blobs := c2pa_attachment_payloads(image_path):
            from remove_ai_watermarks._internal.c2pa import parse_c2pa_chunk

            for blob in c2pa_blobs:
                mkv_c2pa: dict[str, Any] = {}
                parse_c2pa_chunk(blob, mkv_c2pa)
                for key in _C2PA_REPORT_KEYS:
                    if key in mkv_c2pa:
                        result.setdefault(key, str(mkv_c2pa[key]))
        if scan_ebml_av1_ai_obus(image_path, stop_on_first=True):
            result.setdefault("ai_obu", "AI provenance payload in AV1 OBU_METADATA")

    # xAI / Grok signature pair in EXIF or an equivalent container-native field.
    if xai_signature(image_path):
        result.setdefault("xai_signature", "xAI/Grok signature (UUID + Signature blob)")

    # IPTC 2025.1 AI-disclosure XMP fields (Iptc4xmpExt:AISystemUsed etc.) and
    # standalone IPTC DigitalSourceType XMP packets (Meta, Canva, Adobe Premiere).
    if system := iptc_ai_system(image_path):
        result.setdefault("ai_system", f"IPTC 2025.1 AI disclosure ({system})")
    if (b"<x:xmpmeta" in app_scan or b"<?xpacket" in app_scan or b"Iptc4xmpExt:" in app_scan) and (
        xmp_st_match := _XMP_IPTC_SOURCE_TYPE_RE.search(app_scan)
    ):
        st_token = xmp_st_match.group(1).lower()
        iptc_source_label = (
            "compositeWithTrainedAlgorithmicMedia (AI-enhanced)"
            if st_token == b"compositewithtrainedalgorithmicmedia"
            else (
                "compositeSynthetic (AI-generated)"
                if st_token == b"compositesynthetic"
                else "trainedAlgorithmicMedia (AI-generated)"
            )
        )
        result.setdefault("source_type", iptc_source_label)

    # Higgsfield job marker (hf-job-id PNG text chunk); key name kept for compatibility.
    if job := huggingface_job(image_path):
        result.setdefault("huggingface_job", f"Higgsfield job ({job})")
    # Samsung Galaxy AI editing marker (genAIType in PhotoEditor_Re_Edit_Data).
    if (genai := samsung_genai(image_path)) is not None:
        result.setdefault("samsung_genai", f"Samsung Galaxy AI editing marker (genAIType={genai})")
    if image_path.suffix.lower() not in _NON_IMAGE_MEDIA_EXTS and (generator := exif_generator(image_path)):
        result.setdefault("exif_generator", generator[:200] + ("…" if len(generator) > 200 else ""))
    return result


# Ordinary container tags that survive an ffmpeg strip, under ffmpeg's canonical names.
_STANDARD_MEDIA_TAGS: frozenset[str] = frozenset(
    {
        "album",
        "album_artist",
        "artist",
        "bpm",
        "comment",
        "composer",
        "copyright",
        "date",
        "description",
        "disc",
        "genre",
        "grouping",
        "isrc",
        "language",
        "lyrics",
        "performer",
        "publisher",
        "title",
        "track",
    }
)


# A free-text tag that names AI or a voice/music generator is not ordinary.
_AI_MENTION_RE = re.compile(
    r"\b(?:ai|a\.i|aigc|artificial intelligence|suno|udio|elevenlabs|cartesia|mirelo|resemble|synthid|c2pa)"
    r"(?:ai)?\d*\b",
    re.IGNORECASE,
)


def _ordinary_media_tag(key: str, value: object, *, xai_pair_present: bool) -> bool:
    from remove_ai_watermarks._internal.audio_creation import creation_tool

    return (
        isinstance(value, str)
        and bool(value)
        and "\x00" not in value
        and not _is_ai_key(key)
        and _AI_MENTION_RE.search(value) is None
        and creation_tool(value) is None
        and not payload_carries_ai_metadata(value.encode("utf-8", "replace"))
        and not (xai_pair_present and _xai_text_pair_member(key, value))
    )


def _ordinary_media_metadata_args(source_path: Path) -> list[str]:
    """ffmpeg arguments that re-add the source's ordinary tags and chapters."""
    import json
    import subprocess

    from remove_ai_watermarks.video_tools import find_video_tool

    ffprobe = find_video_tool("ffprobe")
    if ffprobe is None:
        logger.warning("ffprobe is unavailable; ordinary tags and chapters of %s are dropped", source_path)
        return []
    command = [ffprobe, "-v", "error", "-show_format", "-show_streams", "-show_chapters", "-of", "json"]
    result = subprocess.run(  # noqa: S603
        [*command, str(source_path)], capture_output=True, check=False
    )
    document: dict[str, Any] = {}
    if result.returncode == 0:
        with contextlib.suppress(ValueError):
            document = json.loads(result.stdout)
    if not document:
        logger.warning("Could not read ordinary tags and chapters of %s; they are dropped", source_path)
        return []

    xai_pair_present = xai_signature(source_path)
    # Ogg keeps the file's tags on its audio stream; elsewhere stream tags describe one
    # stream, and only its language and title are ordinary.
    streams: list[dict[str, Any]] = document.get("streams", [])
    groups: list[dict[str, Any]] = [document.get("format", {}).get("tags", {})]
    args: list[str] = []
    if "ogg" in str(document.get("format", {}).get("format_name", "")).split(","):
        groups += [stream.get("tags", {}) for stream in streams if stream.get("codec_type") == "audio"][:1]
    else:
        for index, stream in enumerate(streams):
            if stream.get("codec_type") in {"attachment", "data"}:
                continue
            for key, value in stream.get("tags", {}).items():
                if key.lower() in {"language", "title"} and _ordinary_media_tag(
                    key, value, xai_pair_present=xai_pair_present
                ):
                    args += [f"-metadata:s:{index}", f"{key.lower()}={value}"]
    for group in groups:
        for key, value in group.items():
            if key.lower() in _STANDARD_MEDIA_TAGS and _ordinary_media_tag(
                key, value, xai_pair_present=xai_pair_present
            ):
                args += ["-metadata", f"{key.lower()}={value}"]
    chapters: list[dict[str, Any]] = document.get("chapters", [])
    titles: list[dict[str, str]] = [chapter.get("tags", {}) for chapter in chapters]
    if chapters and all(
        _ordinary_media_tag(key, value, xai_pair_present=xai_pair_present)
        for tags in titles
        for key, value in tags.items()
    ):
        args += ["-map_chapters", "0"]
    return args


def _strip_with_ffmpeg(source_path: Path, output_path: Path, *, keep_standard: bool = False) -> Path:
    """Strip container metadata from a non-ISOBMFF audio/video file via ffmpeg.

    Uses a lossless stream copy (``-c copy``), so codec data is untouched and only
    container-level tags/chapters are dropped -- the metadata strip for WebM /
    Matroska (EBML), MP3 (ID3), WAV / FLAC / OGG (RIFF / Vorbis comments) that the
    ISOBMFF box walker cannot reach. Uses system FFmpeg or the video extra bundle.
    The output extension should match the source so ``-c copy`` can re-mux.

    ``keep_standard`` re-adds ordinary tags and chapters. If any AI marker is then
    still readable, the strip is repeated without them.
    """
    import subprocess

    from remove_ai_watermarks._internal.ebml import attachment_ordinals, scrub_ebml_av1_ai_obus
    from remove_ai_watermarks.video_encoding import atomic_video_output
    from remove_ai_watermarks.video_tools import require_video_tool

    ffmpeg = require_video_tool("ffmpeg")
    total_attachments, c2pa_ords = attachment_ordinals(source_path)
    attachment_exclusions: list[str] = []
    for ord_idx in c2pa_ords:
        attachment_exclusions.extend(["-map", f"-0:t:{ord_idx}"])
    kept_attachment_tags = ["-map_metadata:s:t", "0:s:t"] if total_attachments > len(c2pa_ords) else []

    suffix = output_path.suffix.lower()
    wav_exclusions = ["-map", "-0:v"] if suffix == ".wav" else []
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(source_path),
        "-map",
        "0",
        *wav_exclusions,
        *attachment_exclusions,
    ]
    # The bare form also blanks chapter titles, which only kept chapters need.
    drop_all = ["-map_metadata", "-1", *kept_attachment_tags, "-map_chapters", "-1"]
    drop_file_and_streams = ["-map_metadata:g", "-1", "-map_metadata:s", "-1", *kept_attachment_tags]
    kept = _ordinary_media_metadata_args(source_path) if keep_standard else []
    audio_fallback_suffixes = {".mka", ".mp3", ".flac", ".ogg", ".oga", ".opus", ".aac"}
    with atomic_video_output(output_path) as temporary_output:

        def run(extra: list[str]) -> subprocess.CompletedProcess[str]:
            completed = subprocess.run(  # noqa: S603
                [
                    *cmd,
                    *(drop_file_and_streams if "-map_chapters" in extra else drop_all),
                    *extra,
                    "-c",
                    "copy",
                    str(temporary_output),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.returncode == 0 and temporary_output.suffix.lower() in {".mkv", ".webm"}:
                scrub_ebml_av1_ai_obus(temporary_output)
            return completed

        result = run(kept)
        if kept and (result.returncode != 0 or get_ai_metadata(temporary_output)):
            logger.warning("Ordinary tags could not be kept for %s; retrying without them", source_path)
            result = run([])
        if suffix in audio_fallback_suffixes and (result.returncode != 0 or get_ai_metadata(temporary_output)):
            logger.warning(
                "Attached picture stream prevented clean strip for %s; retrying without video streams",
                source_path,
            )
            result = run(["-map", "-0:v"])
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg failed to strip metadata from {source_path}: {result.stderr.strip()[:300]}")
    logger.info("Stripped container metadata via ffmpeg -> %s", output_path)
    return output_path


def payload_carries_ai_metadata(raw: bytes) -> bool:
    """Return True when a raw metadata byte payload carries canonical AI provenance markers."""
    from remove_ai_watermarks._internal.constants import AI_GENERATOR_TOKENS

    if (
        c2pa_marker_in(raw)
        or any(marker in raw for marker in AIGC_MARKERS)
        or any(marker in raw for marker in IPTC_AI_MARKERS)
        or any(marker in raw for marker in IPTC_AI_FIELD_MARKERS)
        or xai_signature_in_metadata(raw)
        or samsung_genai_in(raw) is not None
        or generator_from_metadata((), raw) is not None
        or _is_aigc_exif_value(raw)
        or any(_app_metadata_evidence(raw))
    ):
        return True
    text = raw.decode("utf-8", errors="ignore").strip("\x00 ")
    if not text:
        return False
    lower = text.lower()
    return _is_ai_value(text) or any(tok in lower for tok in AI_GENERATOR_TOKENS)


def _jpeg_app_carries_ai(marker: int, payload: bytes) -> bool:
    """Whether a JPEG APPn segment carries AI provenance to drop wholesale (C2PA in
    APP11, an AI XMP packet in APP1, an IPTC "Made with AI" record in APP13). EXIF
    (APP1 ``Exif``) is NOT dropped here -- it is scrubbed tag-by-tag via piexif so
    genuine camera EXIF survives."""
    if not (0xE0 <= marker <= 0xEF):  # only APPn segments carry these
        return False
    # C2PA / JUMBF manifest (APP11).
    if marker == 0xEB and (c2pa_marker_in(payload) or b"jumb" in payload[:256].lower()):
        return True
    # AI XMP packet (APP1): C2PA, a China-AIGC token, or an IPTC digitalSourceType /
    # 2025.1 AI-disclosure marker (which live in XMP, not only the APP13 IIM record).
    if (
        marker == 0xE1
        and payload.startswith(b"http://ns.adobe.com/xap/")
        and (
            c2pa_marker_in(payload)
            or any(m in payload for m in AIGC_MARKERS)
            or any(m in payload for m in IPTC_AI_MARKERS)
            or any(m in payload for m in IPTC_AI_FIELD_MARKERS)
            or xai_signature_in_metadata(payload)
            or generator_from_metadata((), payload) is not None
        )
    ):
        return True
    # IPTC "Made with AI" record (APP13).
    if marker == 0xED and (
        any(m in payload for m in IPTC_AI_MARKERS)
        or any(m in payload for m in IPTC_AI_FIELD_MARKERS)
        or xai_signature_in_metadata(payload)
    ):
        return True
    # A bare / wrapped China TC260 AIGC block (``AIGC{...}`` or ``{"AIGC":{...}}``) glued
    # into ANY APP segment -- some China gens use APP11, APP1, or a near-JFIF APPn. This
    # runs for every APP marker the specific checks above did NOT already claim, so a bare
    # AIGC in APP11 (not a C2PA manifest) is no longer missed by the 0xEB C2PA-only check.
    # ``aigc_label`` detects it anywhere, so removal must drop the carrying segment too
    # (detection<->removal parity). Skip APP1-EXIF (0xE1 ``Exif``): its camera tags are
    # scrubbed tag-by-tag via piexif, not dropped wholesale.
    if not (marker == 0xE1 and payload.startswith(b"Exif")):
        return _is_aigc_exif_value(payload) or any(_app_metadata_evidence(payload))
    return False


def _strip_samsung_trailer(scan_and_tail: bytes) -> bytes:
    """Drop a Samsung Galaxy AI editing trailer appended AFTER the JPEG EOI.

    Galaxy AI records its ``PhotoEditor_Re_Edit_Data`` (``genAIType``) blob as a
    proprietary trailer past the final ``FFD9`` end-of-image, so the verbatim
    scan copy in :func:`_strip_jpeg_metadata_lossless` would carry it through. If
    the marker is present in the post-EOI trailer, truncate at EOI (the coded scan
    is untouched, pixels stay bit-identical). A JPEG with no such trailer -- or a
    non-Samsung trailer (e.g. an MPF multi-picture block) -- is returned unchanged.
    """
    if _SAMSUNG_EDITOR_MARKER not in scan_and_tail:
        return scan_and_tail
    eoi = scan_and_tail.rfind(b"\xff\xd9")
    if eoi == -1 or _SAMSUNG_EDITOR_MARKER not in scan_and_tail[eoi:]:
        return scan_and_tail  # marker not in the post-EOI trailer; leave the scan alone
    return scan_and_tail[: eoi + 2]


def _strip_jpeg_metadata_lossless(source_path: Path, output_path: Path) -> bool:
    """Remove AI metadata from a JPEG WITHOUT re-encoding the DCT scan, so the pixels
    stay bit-identical (the point of "work with originals" -- a metadata strip must not
    degrade the image). Walks the marker segments up to SOS, drops the AI-bearing APP
    segments (:func:`_jpeg_app_carries_ai`), copies the entropy-coded scan verbatim
    (minus a Samsung Galaxy AI trailer past EOI, via :func:`_strip_samsung_trailer`),
    then scrubs AI EXIF tags in place via piexif (which rewrites only the APP1 EXIF,
    leaving genuine camera EXIF and the scan untouched). Returns False if the bytes are
    not a parseable JPEG, so the caller falls back to the near-lossless PIL re-save."""
    import piexif

    data = source_path.read_bytes()
    if not data.startswith(b"\xff\xd8"):
        return False
    out = bytearray(b"\xff\xd8")
    i, n = 2, len(data)
    while i + 1 < n:
        if data[i] != 0xFF:
            return False  # malformed marker boundary: defer to the PIL re-encode fallback
        marker = data[i + 1]
        if marker in (0xDA, 0xD9):  # SOS / EOI -> the coded scan follows; copy verbatim
            out += _strip_samsung_trailer(data[i:])
            break
        if 0xD0 <= marker <= 0xD7 or marker == 0x01:  # standalone markers carry no length
            out += data[i : i + 2]
            i += 2
            continue
        if i + 4 > n:
            return False  # truncated segment header: defer to the PIL re-encode fallback
        seg_len = int.from_bytes(data[i + 2 : i + 4], "big")
        seg_end = i + 2 + seg_len
        if seg_len < 2 or seg_end > n:
            return False  # malformed segment length: defer to the PIL re-encode fallback
        if not _jpeg_app_carries_ai(marker, data[i + 4 : seg_end]):
            out += data[i:seg_end]
        i = seg_end
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(out))
    try:
        exif = piexif.load(str(output_path))
        if _scrub_ai_exif(exif):
            piexif.insert(piexif.dump(exif), str(output_path))
    except Exception:
        logger.debug("piexif EXIF scrub skipped on %s", output_path, exc_info=True)
    return True


def _png_bit_depth(data: bytes) -> int:
    """Bit depth declared in a PNG's IHDR, or 0 when the bytes are not a PNG.

    IHDR is the first chunk and fixed-width: 8 signature bytes, 4 length, 4 type,
    then width/height (8) put the depth byte at offset 24.
    """
    if not data.startswith(PNG_SIGNATURE) or len(data) < 26 or data[12:16] != b"IHDR":
        return 0
    return data[24]


# GIF application extensions that carry playback behaviour, not provenance. Every
# other application extension (XMP ``XMP DataXMP``, C2PA ``C2PA_GIF``, vendor blobs)
# and every comment extension is dropped by the GIF walker.
_GIF_PLAYBACK_APP_IDS: tuple[bytes, ...] = (b"NETSCAPE2.0", b"ANIMEXTS1.0")
_GIF_ICC_APP_ID = b"ICCRGBG1012"


def _strip_gif_metadata_lossless(source_path: Path, output_path: Path, keep_standard: bool) -> bool:
    """Remove metadata extensions from a GIF by walking its blocks, frames untouched.

    Pillow has no GIF path that preserves every frame and palette bit for bit, and the
    generic re-save below would write PNG bytes under a ``.gif`` name and keep only the
    first frame (measured 2026-09-23 on a three-frame file). Image descriptors, local
    colour tables and LZW data are copied verbatim; graphic-control and plain-text
    extensions stay; application extensions survive only for looping and, when
    ``keep_standard``, the ICC profile. Returns False when the bytes are not a walkable
    GIF so the caller can fail safe.
    """
    data = source_path.read_bytes()
    if data[:6] not in (b"GIF87a", b"GIF89a") or len(data) < 13:
        return False
    out = bytearray()
    try:
        packed = data[10]
        pos = 13 + (3 * (2 ** ((packed & 0x07) + 1)) if packed & 0x80 else 0)
        out += data[:pos]

        def sub_blocks_end(start: int) -> int:
            cursor = start
            while True:
                size = data[cursor]
                cursor += 1 + size
                if size == 0:
                    return cursor

        while pos < len(data):
            introducer = data[pos]
            if introducer == 0x3B:  # trailer
                out += data[pos : pos + 1]
                break
            if introducer == 0x2C:  # image descriptor, optional local colour table, LZW data
                local_packed = data[pos + 9]
                table = 3 * (2 ** ((local_packed & 0x07) + 1)) if local_packed & 0x80 else 0
                end = sub_blocks_end(pos + 10 + table + 1)
                out += data[pos:end]
                pos = end
                continue
            if introducer != 0x21:
                return False
            label = data[pos + 1]
            end = sub_blocks_end(pos + 2)
            keep = label in (0xF9, 0x01)
            if label == 0xFF and data[pos + 2] == 11:
                app_id = bytes(data[pos + 3 : pos + 14])
                keep = app_id in _GIF_PLAYBACK_APP_IDS or (keep_standard and app_id == _GIF_ICC_APP_ID)
            if keep:
                out += data[pos:end]
            pos = end
        else:
            return False
    except IndexError:
        return False
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(out))
    return True


def _strip_png_metadata_lossless(source_path: Path, output_path: Path, keep_standard: bool) -> bool:
    """Remove AI metadata from a PNG by rewriting its chunk list, leaving IDAT alone.

    Exists for the depth Pillow cannot hold: it decodes a 16-bit colour PNG to 8 bits
    per channel, so the open+save strip below silently halves the precision of a
    16-bit source (the file goes in at ``Bit Depth 16`` and comes out at 8). Walking
    the chunks instead copies the pixel stream verbatim, so the depth -- and every
    pixel-bearing chunk survives untouched. This is the PNG analogue of
    :func:`_strip_jpeg_metadata_lossless`, and it drops the same chunks the PIL path
    drops: AI-bearing text chunks, ``eXIf`` and the ``caBX`` C2PA store. The standard
    ``iCCP`` colour profile is preserved only when ``keep_standard`` is true, and
    ``eXIf`` is re-emitted scrubbed of AI tags rather than dropped, so a portrait's
    display orientation survives the default strip (issue #98); ``--remove-all``
    drops both.

    Returns False when the bytes are not a walkable PNG, so the caller falls back to
    the PIL re-save.
    """
    import zlib

    from remove_ai_watermarks.forensic_metadata import png_text_decode

    data = source_path.read_bytes()
    if not data.startswith(PNG_SIGNATURE):
        return False
    source_has_xai_pair = xai_signature(source_path)
    out = bytearray(PNG_SIGNATURE)
    view = memoryview(data)
    pos, n = 8, len(data)
    while pos + 8 <= n:
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        chunk_type = data[pos + 4 : pos + 8]
        end = pos + 8 + length + 4  # header + payload + CRC
        if length > n or end > n:
            return False  # malformed length: defer to the PIL re-encode fallback
        payload = data[pos + 8 : pos + 8 + length] if chunk_type in (b"tEXt", b"zTXt", b"iTXt") else b""
        if chunk_type == b"eXIf":
            # Dropped wholesale before, which took the display orientation with it
            # (issue #98). keep_standard re-emits a scrubbed payload; an unparseable
            # one still goes, fail-safe as before.
            scrubbed = _scrubbed_png_exif(data[pos + 8 : pos + 8 + length]) if keep_standard else None
            if scrubbed is not None:
                out += (
                    struct.pack(">I", len(scrubbed))
                    + b"eXIf"
                    + scrubbed
                    + struct.pack(">I", zlib.crc32(b"eXIf" + scrubbed))
                )
        elif not _png_chunk_should_be_dropped(
            chunk_type,
            payload,
            keep_standard,
            png_text_decode,
            xai_pair_present=source_has_xai_pair,
        ):
            out += view[pos:end]
        if chunk_type == b"IEND":
            break
        pos = end
    else:
        return False  # ran out of bytes before IEND: not a complete PNG
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as stream:
        stream.write(out)
    return True


_WEBP_FRAME_CHUNKS = frozenset({b"ALPH", b"VP8 ", b"VP8L"})


def _riff_chunks(data: bytes, start: int, end: int) -> list[tuple[bytes, bytes]] | None:
    """Split a RIFF chunk list, or None when a chunk overruns ``end``."""
    chunks: list[tuple[bytes, bytes]] = []
    while start + 8 <= end:
        (size,) = struct.unpack_from("<I", data, start + 4)
        payload_end = start + 8 + size
        if payload_end > end:
            return None
        chunks.append((data[start : start + 4], data[start + 8 : payload_end]))
        start = payload_end + (size & 1)
    return chunks if start >= end else None


def _riff_bytes(kind: bytes, payload: bytes) -> bytes:
    return kind + struct.pack("<I", len(payload)) + payload + b"\x00" * (len(payload) & 1)


def _strip_webp_metadata_lossless(source_path: Path, output_path: Path, keep_standard: bool) -> bool:
    """Remove metadata from an animated WebP by rewriting its chunks, frames untouched.

    Keeps the canvas, animation and frame chunks, plus the colour profile and AI-scrubbed
    EXIF when ``keep_standard``; XMP, C2PA and unknown chunks go. Returns False when the
    bytes are not a walkable WebP.
    """
    data = source_path.read_bytes()
    if data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        return False
    end = 8 + int.from_bytes(data[4:8], "little")
    chunks = _riff_chunks(data, 12, end) if end <= len(data) else None
    if not chunks or chunks[0][0] != b"VP8X" or len(chunks[0][1]) < 10:
        return False
    kept: list[tuple[bytes, bytes]] = []
    for kind, payload in chunks[1:]:
        if kind == b"ANMF":
            frame = _riff_chunks(payload, 16, len(payload)) if len(payload) >= 16 else None
            if frame is None:
                return False
            payload = payload[:16] + b"".join(_riff_bytes(k, v) for k, v in frame if k in _WEBP_FRAME_CHUNKS)
        elif kind == b"EXIF":
            scrubbed = _scrubbed_png_exif(payload) if keep_standard else None
            if scrubbed is None:
                continue
            payload = scrubbed
        elif kind not in {b"ANIM", *_WEBP_FRAME_CHUNKS} and not (kind == b"ICCP" and keep_standard):
            continue
        kept.append((kind, payload))
    kinds = {kind for kind, _ in kept}
    header = bytearray(chunks[0][1])
    for flag, kind in ((0x20, b"ICCP"), (0x08, b"EXIF"), (0x04, b"XMP ")):
        if kind not in kinds:
            header[0] &= ~flag & 0xFF
    body = b"WEBP" + _riff_bytes(b"VP8X", bytes(header)) + b"".join(_riff_bytes(k, v) for k, v in kept)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return True


def _scrubbed_png_exif(payload: bytes) -> bytes | None:
    """Scrub AI tags from a PNG ``eXIf`` payload, returning the bytes to keep.

    The payload is the bare TIFF structure, which piexif loads directly; the shared
    AI scrub runs and the result is re-dumped in the same bare form. Returns None when
    the payload does not parse as EXIF, so the caller drops it exactly as before.
    """
    import piexif

    try:
        exif = piexif.load(payload)
        _scrub_ai_exif(exif)
        dumped = piexif.dump(exif)
        return dumped[6:] if dumped.startswith(b"Exif\x00\x00") else dumped
    except Exception:
        logger.debug("unparseable eXIf payload; dropped", exc_info=True)
        return None


def _xai_text_pair_member(key: str, value: object) -> bool:
    """Whether one standard text item is a member of an already-proven xAI pair."""
    if not isinstance(value, str):
        return False
    normalized = key.lower().replace("-", "").replace("_", "")
    if normalized in {"description", "imagedescription", "captionabstract"}:
        return _XAI_SIGNATURE_RE.search(value) is not None
    if normalized in {"author", "artist", "creator", "byline"}:
        return _UUID_RE.fullmatch(value.strip()) is not None
    return False


def _keep_standard_text_metadata(
    key: str,
    value: object,
    keep_standard: bool,
    *,
    xai_pair_present: bool = False,
) -> bool:
    """Whether a text metadata item is standard and free of AI provenance."""
    return (
        keep_standard
        and key in STANDARD_METADATA_KEYS
        and not _is_ai_key(key)
        and not (isinstance(value, str) and (_is_ai_value(value) or _is_aigc_exif_value(value)))
        and not (xai_pair_present and _xai_text_pair_member(key, value))
    )


def _png_chunk_should_be_dropped(
    chunk_type: bytes,
    payload: bytes,
    keep_standard: bool,
    decode: Callable[[str, bytes], str],
    *,
    xai_pair_present: bool = False,
) -> bool:
    """True when a PNG chunk must be dropped by the lossless strip.

    Mirrors the keep/drop decisions the PIL path makes over ``img.info``: a text
    chunk survives only when ``keep_standard`` and its keyword is standard and its
    text names no AI generator; ``eXIf`` and the ``caBX`` C2PA store always go.
    ``iCCP`` follows ``keep_standard``. Pixel-bearing chunks such as IHDR, IDAT,
    PLTE, and IEND are copied through.
    """
    if chunk_type == C2PA_CHUNK_TYPE or chunk_type == b"eXIf":
        return True
    if chunk_type == b"iCCP":
        return not keep_standard
    if chunk_type not in (b"tEXt", b"zTXt", b"iTXt"):
        return False
    keyword, _, text = decode(chunk_type.decode("ascii"), payload).partition("\x00")
    return not _keep_standard_text_metadata(
        keyword,
        text,
        keep_standard,
        xai_pair_present=xai_pair_present,
    )


# Fallback extension -> PIL save format, used only when the content sniff is
# inconclusive (never for JPEG re-encode of lossless content).
_EXT_TO_PIL_FORMAT = {**dict.fromkeys(JPEG_SUFFIXES, "JPEG"), ".webp": "WEBP", ".png": "PNG"}


def _sniff_image_format(head: bytes) -> str | None:
    """Actual raster format from a file's leading magic bytes (>= 12 bytes), as a PIL
    format name ("JPEG"/"PNG"/"WEBP"), or None when unrecognized. The file EXTENSION is
    unreliable because an input may carry a mismatched one (for example, PNG content
    served as ``.jpg``). Choosing the save format by extension re-encodes a lossless PNG/WebP into a
    real JPEG, silently degrading the pixels -- so the strip routes on content instead.
    ISOBMFF/GIF are handled before this point or fall through to PNG; only the
    lossy-vs-lossless distinction that matters here is resolved."""
    if head[:2] == b"\xff\xd8":
        return "JPEG"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "WEBP"
    return None


_JXL_CONTAINER_MAGIC = b"\x00\x00\x00\x0cJXL \r\n\x87\n"
# Accepted on their magic alone: no local parser walks them, and the ffmpeg strip path
# fails on its own when one is unreadable. JPEG XL codestream, FLV, ID3, FLAC, Ogg.
_MAGIC_ONLY: tuple[bytes, ...] = (b"\xff\x0a", b"FLV", b"ID3", b"fLaC", b"OggS")
_PILLOW_RASTERS = frozenset({"png", "jpeg", "webp", "gif", "bmp", "tiff"})


def _tiling_reason(kind: str, ends: Iterable[int], size: int) -> str | None:
    """None when the last top-level element ends at EOF; a truncation leaves a gap."""
    end = max(ends, default=0)  # top-level end offsets only increase
    if end == size:
        return None
    return f"the {kind} structure stops at byte {end} of {size} (truncated or corrupt)"


def _pixel_stack_decodes(path: Path) -> bool:
    """Whether the optional pixel stack decodes ``path``; False when it is absent."""
    from remove_ai_watermarks.optional_deps import pixels_available

    if not pixels_available():
        return False
    from remove_ai_watermarks import image_io

    return image_io.imread(path) is not None


@functools.lru_cache(maxsize=8)
def _unreadable_reason_cached(path_str: str, _mtime_ns: int, size: int) -> str | None:
    from pathlib import Path as _Path

    from PIL import Image

    from remove_ai_watermarks._internal.ebml import EBML_MAGIC, iter_top_level_ends
    from remove_ai_watermarks._internal.isobmff import iter_file_boxes
    from remove_ai_watermarks.forensic_metadata import sniff_format

    path = _Path(path_str)
    if size == 0:
        return "the file is empty"
    if path.suffix.lower() == ".svg":
        from remove_ai_watermarks._internal.svg import has_svg_root

        try:
            raw_text = path.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            return f"cannot be read as UTF-8 SVG: {exc}"
        return None if has_svg_root(raw_text) else "the content is not a valid SVG image"
    with path.open("rb") as stream:
        head = stream.read(32)
        kind = sniff_format(head)
        if kind.startswith("isobmff:") or head.startswith(_JXL_CONTAINER_MAGIC):
            return _tiling_reason("ISOBMFF box", (end for _s, end, _t, _p in iter_file_boxes(stream, 0, size)), size)
        if head.startswith(EBML_MAGIC):
            return _tiling_reason("EBML element", iter_top_level_ends(stream, size), size)
    if kind in _PILLOW_RASTERS:
        try:
            with Image.open(path) as image:
                image.load()
        except Image.DecompressionBombError:
            return None  # readable, merely too large for a precautionary full decode
        except Exception as exc:
            # The pixel stack decodes some rasters Pillow rejects (a PNG with a bad eXIf
            # CRC), and strip_and_verify recovers those through it, so they are readable.
            return None if _pixel_stack_decodes(path) else f"the image cannot be decoded: {exc}"
        return None
    if head.startswith(b"RIFF") and len(head) >= 8:
        declared = 8 + struct.unpack_from("<I", head, 4)[0]
        return None if declared <= size else f"the RIFF header declares {declared} bytes but the file has {size}"
    mpeg_audio_sync = len(head) > 1 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0
    if head.startswith(_MAGIC_ONLY) or mpeg_audio_sync:
        return None
    return "the content is not a recognized image, video or audio container"


def unreadable_reason(path: Path) -> str | None:
    """Why ``path`` is not a readable image, video or audio container, or None.

    The metadata scanners read raw bytes, so on a file that is not a container at all
    they find nothing and say so, which is the same answer a real file without metadata
    gets. Callers that report "no metadata" or "stripped" ask this first, so an
    unreadable input fails instead of reading as clean. Rasters must fully decode in
    Pillow or, when it is installed, the pixel stack; ISOBMFF boxes and EBML elements
    must tile the file, which is what a truncation breaks; a RIFF file must hold its
    declared size. The formats in ``_MAGIC_ONLY`` and MPEG audio frames have no local
    walker and pass on their magic. Memoized on (path, mtime, size): one command asks
    several times about the same input.
    """
    try:
        stat = path.stat()
        return _unreadable_reason_cached(str(path), stat.st_mtime_ns, stat.st_size)
    except OSError as exc:
        return f"cannot be read: {exc}"


def strip_and_verify(
    source_path: Path,
    output_path: Path | None = None,
    *,
    keep_standard: bool = True,
) -> tuple[Path, dict[str, str]]:
    """Strip AI metadata, then RE-SCAN the output and report what survived.

    :func:`remove_ai_metadata` is deliberately fail-safe: a file PIL cannot decode is
    copied through UNCHANGED rather than crashing a caller, and the path it returns is
    indistinguishable from a real strip. This wrapper is what a caller reporting an
    outcome uses instead: it refuses a source :func:`unreadable_reason` rejects with
    ``ValueError`` before writing anything, because a copy-through of bytes nothing can
    parse may carry no marker a re-scan sees, and then re-scans what it wrote. A
    Samsung C2PA compatibility case exposed the original gap when `metadata --remove`
    reported success while the output still read as AI.

    If markers survive but OpenCV can still decode the raster, the verified path
    normalizes the container through :mod:`image_io` and scans once more. This
    intentionally drops standard metadata on that recovery path because the original
    container is too malformed for the metadata-preserving decoder.

    Returns ``(output_path, surviving_markers)``; an empty mapping means a real strip.
    When a marker survives nothing is written: an in-place source keeps its original
    bytes, and a separate output is not created or replaced.
    """
    if (reason := unreadable_reason(source_path)) is not None:
        raise ValueError(f"cannot read {source_path.name}: {reason}")
    return _strip_and_rescan(source_path, output_path, keep_standard=keep_standard)


def strip_written_output(path: Path, *, keep_standard: bool = True) -> dict[str, str]:
    """Strip ``path`` in place and return the markers that survived.

    For a file whose pixels this run has already decoded or written itself, so the
    readability probe that :func:`strip_and_verify` runs first would only decode
    them a second time.
    """
    return _strip_and_rescan(path, path, keep_standard=keep_standard)[1]


def _strip_and_rescan(
    source_path: Path,
    output_path: Path | None,
    *,
    keep_standard: bool,
) -> tuple[Path, dict[str, str]]:
    """Strip and verify on a staged sibling; publish it only when no marker survives."""
    import shutil

    from remove_ai_watermarks._internal.utils import staged_sibling

    out = source_path if output_path is None else output_path
    # Keep a symlinked destination pointing at its file, as a direct write would.
    target = out.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with staged_sibling(target) as staged:
            if leftover := _strip_staged(source_path, staged, keep_standard=keep_standard):
                raise _MarkersSurvived(leftover)
            if target.exists():
                shutil.copymode(target, staged)
    except _MarkersSurvived as exc:
        return out, exc.markers
    return out, {}


class _MarkersSurvived(Exception):
    """Abandon a staged strip whose re-scan still finds AI metadata."""

    def __init__(self, markers: dict[str, str]) -> None:
        super().__init__(", ".join(sorted(markers)))
        self.markers = markers


def _strip_staged(source_path: Path, out: Path, *, keep_standard: bool) -> dict[str, str]:
    """Strip ``source_path`` into ``out`` and return the markers that survived."""
    remove_ai_metadata(source_path, out, keep_standard=keep_standard)
    remaining = get_ai_metadata(out)
    if not remaining:
        return {}

    try:
        import cv2

        from remove_ai_watermarks import image_io
    except ImportError:
        # The raster normalization is a recovery step, not the strip itself, and the
        # default package ships without the pixel stack. Reporting the survivors is the
        # documented outcome of "could not normalize"; crashing here made a metadata-only
        # install fail on exactly the files this branch exists to rescue.
        logger.warning("AI metadata survived stripping and the pixel stack is absent: path=%s", source_path)
        return remaining

    image = None if _frame_count(out) > 1 else image_io.imread(out, cv2.IMREAD_UNCHANGED)
    if image is None:
        return remaining
    logger.warning(
        "AI metadata survived stripping; normalizing decodable raster: path=%s fields=%s",
        source_path,
        ",".join(sorted(remaining)),
    )
    if not image_io.imwrite(out, image):
        raise OSError(f"Failed to normalize image after incomplete metadata stripping: {source_path}")
    return get_ai_metadata(out)


def _frame_count(path: Path) -> int:
    """Count the frames Pillow sees; an unreadable file counts as one."""
    from PIL import Image

    try:
        with Image.open(path) as image:
            return int(getattr(image, "n_frames", 1))
    except Exception:
        return 1


def remove_ai_metadata(
    source_path: Path,
    output_path: Path | None = None,
    keep_standard: bool = True,
) -> Path:
    """Remove supported AI metadata from an image, video, or audio file.

    Strips EXIF AI tags, PNG text chunks, and C2PA provenance manifests
    while optionally preserving standard image metadata (Author, Title, etc.).
    ISOBMFF uses targeted patches; the ffmpeg stream-copy route re-adds ordinary
    tags and chapters when ``keep_standard`` is set.

    Args:
        source_path: Path to the source media file.
        output_path: Output path (None = overwrite source).
        keep_standard: If True, preserve standard image metadata fields.

    Returns:
        Path to the cleaned media file.
    """
    import piexif
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    if output_path is None:
        output_path = source_path

    if source_path.suffix.lower() == ".svg":
        from remove_ai_watermarks.text import remove_text_metadata

        raw_text = source_path.read_bytes().decode("utf-8")
        res = remove_text_metadata(raw_text, output_path=None, keep_standard=keep_standard)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(res.cleaned_text.encode("utf-8"))
        logger.info("Stripped SVG AI metadata → %s", output_path)
        return output_path

    # ISOBMFF containers (AVIF/HEIF/JPEG-XL images, MP4/MOV/M4V video, M4A audio):
    # strip C2PA + AI-label boxes at the container level without re-encoding.
    # Avoids needing PIL plugins (pillow-heif / pillow-jxl) and preserves the
    # codestream bit-for-bit. MP4/MOV/M4A are ISOBMFF too, so the same top-level
    # uuid/jumb box walker applies. Known media suffixes take the bounded,
    # offset-preserving streaming path; images retain the in-memory item scrub
    # needed for XMP/EXIF inside mdat/idat. Route the remaining formats by suffix
    # OR by an ``ftyp`` content sniff.
    from remove_ai_watermarks._internal.isobmff import (
        is_isobmff,
        strip_isobmff_image_file,
        strip_isobmff_media_file,
    )

    with open(source_path, "rb") as f:
        head = f.read(26)
    if source_path.suffix.lower() in _STREAMING_ISOBMFF_EXTS and is_isobmff(head):
        from remove_ai_watermarks._internal.audio_creation import audio_creation_tool

        stripped, native_ai_blanked = strip_isobmff_media_file(
            source_path, output_path, strip_audio_comments=audio_creation_tool(source_path) is not None
        )
        logger.info(
            "Stream-blanked %d AI-provenance box(es) and %d native AI metadata tag(s) → %s",
            stripped,
            native_ai_blanked,
            output_path,
        )
        return output_path
    if source_path.suffix.lower() in _ISOBMFF_EXTS or is_isobmff(head):
        stripped, tc260_blanked, blanked, exif_blanked = strip_isobmff_image_file(source_path, output_path)
        logger.info(
            "Stream-stripped %d AI-provenance box(es), blanked %d native TC260 tag(s) + "
            "%d meta-box XMP packet(s) + %d EXIF token(s) → %s",
            stripped,
            tc260_blanked,
            blanked,
            exif_blanked,
            output_path,
        )
        return output_path

    # Non-ISOBMFF audio/video (WebM/Matroska EBML, AVI/FLV, MP3 ID3,
    # WAV/FLAC/OGG): the
    # box walker can't reach these, so strip container metadata losslessly via
    # ffmpeg (-c copy -- codec data untouched).
    if source_path.suffix.lower() in _FFMPEG_STRIP_EXTS:
        return _strip_with_ffmpeg(source_path, output_path, keep_standard=keep_standard)

    # Route on the actual content format, not the extension. PNG content may be served
    # as .jpg, and trusting the extension would push a
    # lossless PNG/WebP through the lossy JPEG re-encode below just because its name
    # ends .jpg, breaking the "work with originals" invariant.
    true_fmt = _sniff_image_format(head)

    if head[:6] in (b"GIF87a", b"GIF89a"):
        if _strip_gif_metadata_lossless(source_path, output_path, keep_standard):
            return output_path
        logger.warning("Could not walk the blocks of GIF %s; copied through unchanged", source_path)
        if output_path != source_path:
            import shutil

            output_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_path, output_path)
        return output_path

    if head[:4] in (b"II*\x00", b"MM\x00*"):
        from remove_ai_watermarks._internal.tiff_strip import strip_tiff_metadata_lossless

        if strip_tiff_metadata_lossless(source_path, output_path, keep_standard=keep_standard):
            return output_path
        raise ValueError(f"could not walk TIFF/DNG structure losslessly: {source_path.name}")
    if head[:4] in (b"II+\x00", b"MM\x00+"):
        raise ValueError(f"metadata removal does not support BigTIFF containers: {source_path.name}")

    # JPEG: strip AI metadata at the byte level so the DCT scan (the pixels) is NOT
    # re-encoded. The PIL open+save path below is lossy for JPEG (a q95 re-encode that
    # would undo the quality-preserving writes of the removal pipelines); this keeps a
    # JPEG bit-identical outside its APP metadata segments. Falls through on a
    # non-parseable JPEG. Only when keep_standard: the lossless walk drops AI segments
    # but preserves standard ones, so a keep_standard=False caller (strip EVERYTHING)
    # must use the full re-encode path below instead.
    if keep_standard and true_fmt == "JPEG" and _strip_jpeg_metadata_lossless(source_path, output_path):
        return output_path

    # PNG deeper than 8 bits: Pillow cannot hold 16-bit colour, so the open+save path
    # below would return the image at half its precision without saying so. Walk the
    # chunks instead, which copies IDAT verbatim. Only for >8-bit sources: at 8 bits
    # PIL is not lossy, and this keeps the shipped path for every ordinary PNG.
    if true_fmt == "PNG" and _png_bit_depth(head) > 8:
        if _strip_png_metadata_lossless(source_path, output_path, keep_standard):
            return output_path
        logger.warning("Could not walk the chunks of 16-bit PNG %s; falling back to an 8-bit re-save", source_path)

    # Fail-safe for a truncated / corrupt image: PIL raises OSError when it decodes a
    # partial file (`img.copy()` / `img.save()` below), which would crash a direct
    # library caller (a web worker 500s on a partial upload). Probe decodability first;
    # if it fails, copy the input through unchanged and return -- we cannot strip what we
    # cannot parse, but we never raise (mirrors strip_c2pa_boxes' fail-safe).
    try:
        with Image.open(source_path) as _probe:
            _probe.load()
    except Exception:
        logger.warning("Could not decode %s to strip metadata (truncated/corrupt); copied through", source_path)
        if output_path != source_path:
            import shutil

            output_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_path, output_path)
        return output_path

    # Pillow's save below keeps one frame. Animated PNG and WebP keep theirs through a
    # chunk walk; any other animation is refused rather than flattened. JPEG is exempt:
    # an MPO's extra images are previews and gain maps of the same photo.
    if true_fmt != "JPEG" and _frame_count(source_path) > 1:
        animated_fmt = _EXT_TO_PIL_FORMAT.get(output_path.suffix.lower(), true_fmt)
        same_format = animated_fmt == true_fmt or _EXT_TO_PIL_FORMAT.get(source_path.suffix.lower()) != true_fmt
        walker = {"PNG": _strip_png_metadata_lossless, "WEBP": _strip_webp_metadata_lossless}.get(true_fmt or "")
        if walker is not None and same_format and walker(source_path, output_path, keep_standard):
            return output_path
        raise ValueError(f"metadata removal would drop animation frames: {source_path.name}")

    # Read image and filter metadata
    with Image.open(source_path) as source_image:
        source_exif_bytes = exif_bytes_from_image(source_image)
        source_has_xai_pair = xai_signature(source_path)
        img = source_image.copy()
        # Pick the save format. Honor the caller's output extension (so a deliberate
        # source.png -> output.jpg conversion still works) UNLESS the SOURCE is misnamed
        # -- a lossless PNG/WebP whose extension lies (served as .jpg). There the output
        # extension only inherited the source's wrong name, so re-encoding to JPEG would
        # silently degrade an original; preserve the true content format instead.
        source_ext_fmt = _EXT_TO_PIL_FORMAT.get(source_path.suffix.lower())
        if true_fmt is not None and true_fmt != source_ext_fmt:
            fmt = true_fmt  # misnamed source: never let a lying extension force a re-encode
        else:
            fmt = _EXT_TO_PIL_FORMAT.get(output_path.suffix.lower()) or true_fmt or "PNG"

        save_kwargs: dict[str, Any] = {"format": fmt}
        if fmt == "JPEG":
            # JPEG output is unavoidably lossy, so minimize the loss: high quality
            # and no chroma subsampling (4:4:4). Without these PIL defaults to
            # quality 75 + 4:2:0, which visibly degrades a re-saved image.
            save_kwargs["quality"] = 95
            save_kwargs["subsampling"] = 0
            if img.mode in ("RGBA", "P"):
                img = img.convert("RGB")
        elif fmt == "WEBP":
            # Preserve the WebP container losslessly instead of silently rewriting
            # it as PNG (which changes the format and bloats the file).
            save_kwargs["lossless"] = True
            if img.mode == "P":  # WebP cannot encode palette mode
                img = img.convert("RGBA" if "transparency" in img.info else "RGB")

        # Collect non-AI metadata
        kept_meta: dict[str, str] = {}
        exif_data = None

        for key, value in img.info.items():
            if not isinstance(key, str):
                continue
            if key == "exif":
                with contextlib.suppress(Exception):
                    exif_data = piexif.load(value)
                continue
            if key in ("dpi", "gamma"):
                save_kwargs[key] = value
                continue
            # NovelAI and TC260 can stamp AI provenance into standard Title/Source/
            # Description fields. Share this decision with the lossless PNG walker.
            if _keep_standard_text_metadata(
                key,
                value,
                keep_standard,
                xai_pair_present=source_has_xai_pair,
            ):
                kept_meta[key] = str(value) if not isinstance(value, str) else value

        if source_exif_bytes:
            with contextlib.suppress(Exception):
                exif_data = piexif.load(source_exif_bytes)

        # Apply cleaned metadata
        if save_kwargs["format"] == "PNG" and kept_meta:
            pnginfo = PngInfo()
            for k, v in kept_meta.items():
                pnginfo.add_text(k, v)
            save_kwargs["pnginfo"] = pnginfo

        if keep_standard and isinstance(img.info.get("icc_profile"), bytes) and img.info["icc_profile"]:
            # Forward the profile explicitly rather than trusting each saver's
            # im.info fallback (PNG has one; the others are not contractual), so
            # the default strip keeps the image's colour for every output format.
            save_kwargs["icc_profile"] = img.info["icc_profile"]
        if exif_data and save_kwargs["format"] in ("JPEG", "PNG", "WEBP") and keep_standard:
            # Scrub AI-provenance EXIF tags (xAI/Grok signature, generator tokens)
            # while keeping genuine camera/editor EXIF, orientation included. PNG
            # and WebP outputs used to drop EXIF entirely, which took the display
            # orientation with it: a portrait came back tagged horizontal (issue
            # #98). --remove-all drops EXIF wholesale in every output format.
            if removed := _scrub_ai_exif(exif_data):
                logger.info("Scrubbed AI EXIF tag(s): %s", ", ".join(removed))
            with contextlib.suppress(Exception):
                save_kwargs["exif"] = piexif.dump(exif_data)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not keep_standard:
            # Pillow's PNG/WebP/JPEG savers fall back to im.info["icc_profile"], so a
            # profile would survive a strip that promised to remove everything.
            # --remove-all drops it; the default strip keeps it (display fidelity,
            # issue #98), which is also what the lossless walkers do.
            img.info.pop("icc_profile", None)
        img.save(output_path, **save_kwargs)

    logger.info("Stripped AI metadata → %s", output_path)
    return output_path


def strip_raster_bytes_ai_metadata(
    raw: bytes,
    *,
    keep_standard: bool = True,
    strip: bool = True,
) -> tuple[bytes, str | None, dict[str, str], dict[str, Any]]:
    """Inspect embedded raster bytes (JPEG/PNG/WebP/GIF/AVIF/HEIF/JXL/TIFF) and strip AI metadata.

    Used by SVG provenance inspection/cleaning to process ``data:image/...;base64,``
    payloads with the exact same scanners and lossless container walkers as standalone
    files. Returns ``(cleaned_bytes, format_name, ai_markers, c2pa_info)``.

    When ``raw`` is not a supported raster or carries no AI metadata, returns
    ``(raw, fmt, {}, {})`` with ``raw`` untouched. When ``strip`` is False, runs
    read-only inspection and returns ``raw`` unchanged. When AI metadata is detected
    but cannot be stripped cleanly, returns ``raw`` unchanged so post-strip
    verification sees the surviving markers and fails closed.
    """
    import tempfile
    from pathlib import Path as _Path

    from remove_ai_watermarks._internal.c2pa import extract_c2pa_info
    from remove_ai_watermarks.forensic_metadata import sniff_format

    sniffed = sniff_format(raw[:16])
    fmt_entry = {
        "jpeg": ("JPEG", ".jpg"),
        "png": ("PNG", ".png"),
        "webp": ("WEBP", ".webp"),
        "gif": ("GIF", ".gif"),
        "tiff": ("TIFF", ".tiff"),
    }.get(sniffed)
    if fmt_entry is None:
        if raw.startswith(_JXL_CONTAINER_MAGIC) or sniffed == "isobmff:jxl ":
            fmt_entry = ("JXL", ".jxl")
        elif sniffed.startswith("isobmff:"):
            brand = sniffed.split(":", 1)[1].strip().lower()
            if brand in {"avif", "avis"}:
                fmt_entry = ("AVIF", ".avif")
            elif brand in {"heic", "heix", "hevc", "hevx", "heim", "heis", "mif1", "msf1"}:
                fmt_entry = ("HEIF", ".heic")
    if fmt_entry is None:
        return raw, None, {}, {}
    fmt, suffix = fmt_entry

    with tempfile.TemporaryDirectory(prefix="raiw_svg_raster_") as tmp_dir:
        src = _Path(tmp_dir) / f"embedded{suffix}"
        src.write_bytes(raw)
        if not has_ai_metadata(src):
            return raw, fmt, {}, {}
        markers = get_ai_metadata(src)
        c2pa_info = extract_c2pa_info(src)
        if not markers:
            markers = {"embedded_ai_metadata": f"{fmt} AI metadata"}
        if not strip:
            return raw, fmt, markers, c2pa_info

        out = _Path(tmp_dir) / f"cleaned{suffix}"
        try:
            _, leftover = strip_and_verify(src, out, keep_standard=keep_standard)
        except (OSError, RuntimeError, ValueError):
            logger.warning("Embedded %s raster AI metadata could not be stripped", fmt, exc_info=True)
            return raw, fmt, markers, c2pa_info
        if leftover or not out.exists():
            return raw, fmt, markers, c2pa_info
        return out.read_bytes(), fmt, markers, c2pa_info


# ── Per-file probe memoization ──────────────────────────────────────────────
# One ``identify`` reaches each of these twice (``get_ai_metadata`` internally, then
# ``extract_provenance_evidence``), and each call re-walks the container -- the
# ISOBMFF/EBML walks in ``aigc_label`` and the file-tail read in ``samsung_genai``
# are the expensive ones. Keyed on (path, mtime_ns, size) so an in-place rewrite
# invalidates; ``maxsize`` bounds memory to a handful of entries.


@functools.lru_cache(maxsize=4)
def _aigc_label_cached(path_str: str, _mtime_ns: int, _size: int) -> dict[str, str] | None:
    from pathlib import Path as _Path

    return _aigc_label_impl(_Path(path_str))


def aigc_label(image_path: Path) -> dict[str, str] | None:
    """See :func:`_aigc_label_impl`; memoized per file content."""
    key = _stat_key(image_path)
    if key is None:
        return _aigc_label_impl(image_path)
    result = _aigc_label_cached(*key)
    return dict(result) if result is not None else None


@functools.lru_cache(maxsize=4)
def _huggingface_job_cached(path_str: str, _mtime_ns: int, _size: int) -> str | None:
    from pathlib import Path as _Path

    return _huggingface_job_impl(_Path(path_str))


def huggingface_job(image_path: Path) -> str | None:
    """See :func:`_huggingface_job_impl`; memoized per file content."""
    key = _stat_key(image_path)
    if key is None:
        return _huggingface_job_impl(image_path)
    return _huggingface_job_cached(*key)


@functools.lru_cache(maxsize=4)
def _samsung_genai_cached(path_str: str, _mtime_ns: int, _size: int) -> int | None:
    from pathlib import Path as _Path

    return _samsung_genai_impl(_Path(path_str))


def samsung_genai(image_path: Path) -> int | None:
    """See :func:`_samsung_genai_impl`; memoized per file content."""
    key = _stat_key(image_path)
    if key is None:
        return _samsung_genai_impl(image_path)
    return _samsung_genai_cached(*key)


@functools.lru_cache(maxsize=4)
def _iptc_ai_system_cached(path_str: str, _mtime_ns: int, _size: int) -> str | None:
    from pathlib import Path as _Path

    return _iptc_ai_system_impl(_Path(path_str))


def iptc_ai_system(image_path: Path) -> str | None:
    """See :func:`_iptc_ai_system_impl`; memoized per file content."""
    key = _stat_key(image_path)
    if key is None:
        return _iptc_ai_system_impl(image_path)
    return _iptc_ai_system_cached(*key)


@functools.lru_cache(maxsize=4)
def _xai_signature_cached(path_str: str, _mtime_ns: int, _size: int) -> bool:
    from pathlib import Path as _Path

    return _xai_signature_impl(_Path(path_str))


def xai_signature(image_path: Path) -> bool:
    """See :func:`_xai_signature_impl`; memoized per file content."""
    key = _stat_key(image_path)
    if key is None:
        return _xai_signature_impl(image_path)
    return _xai_signature_cached(*key)


def tc260_video_platform(producer: str) -> str | None:
    """Name a registered TC260 producer, preserving multi-model organization labels."""
    from remove_ai_watermarks._internal.tc260_producers import producer_for_code

    row = producer_for_code(producer)
    return row.video_platform if row else None


def platform_from_container_metadata(markers: dict[str, str]) -> str | None:
    """Map supported container/C2PA/TC260/audio marker text to its generating platform."""
    if not markers:
        return None
    from remove_ai_watermarks._internal.c2pa import c2pa_vendor_platform, claim_generator_platform, generating_issuer
    from remove_ai_watermarks._internal.constants import C2PA_SIGNER_PLATFORM_BY_ORG

    if "ai_issuer" in markers:
        markers = {**markers, "issuer": generating_issuer(markers)}

    for key in ("claim_generator", "ai_tool", "ai_disclosure"):
        if (val := markers.get(key, "")) and (platform := (claim_generator_platform(val) or c2pa_vendor_platform(val))):
            return platform
    if platform := (
        c2pa_vendor_platform(markers.get("app_provenance", ""))
        or c2pa_vendor_platform("\n".join(value for key, value in markers.items() if key != "ai_model"))
    ):
        return platform
    issuer = markers.get("issuer", "")
    if signer_platform := next(
        (C2PA_SIGNER_PLATFORM_BY_ORG[org] for org in C2PA_SIGNER_PLATFORM_BY_ORG if org in issuer),
        None,
    ):
        return signer_platform
    if "aigc_label" in markers:
        return tc260_video_platform(markers.get("aigc_producer", "")) or "China AIGC-labeled content (TC260 standard)"
    app_aigc = markers.get("app_aigc", "").removesuffix(CAPCUT_NONVISUAL_SUFFIX)
    if app_aigc.startswith("App AIGC disclosure (") and app_aigc.endswith(")"):
        return app_aigc.removeprefix("App AIGC disclosure (").removesuffix(")")
    if (app_provenance := markers.get("app_provenance", "")).startswith(
        "App export provenance ("
    ) and app_provenance.endswith(")"):
        return app_provenance.removeprefix("App export provenance (").removesuffix(")")
    if "kling_sei" in markers:
        return tc260_video_platform("kling")
    if "xai_signature" in markers:
        return "xAI Grok Imagine"
    if any(key.lower() in TOPAZ_VIDEO_METADATA_KEYS for key in markers) or (
        markers.get("description", "").strip() == TOPAZ_AI_DESCRIPTION.decode("ascii")
    ):
        return "Topaz Labs"
    if any(key.lower() in LOCAL_GENERATION_METADATA_KEYS for key in markers):
        return "Stable Diffusion / local pipeline (Automatic1111, ComfyUI, InvokeAI)"
    if audio_gen := markers.get("audio_generator", "").strip():
        return claim_generator_platform(audio_gen) or audio_gen
    return None


# ── Shared with the portable metadata record ────────────────────────
# `metadata_record` must read exactly the windows and markers the file path reads: a
# record built from a different window is a record whose verdict can disagree with
# `identify` on the same image. Aliased rather than renamed because the private names
# are load-bearing in this module's own tests and in a corpus script.
QUICK_SCAN_BYTES = _QUICK_SCAN_BYTES
SAMSUNG_EDITOR_MARKER = _SAMSUNG_EDITOR_MARKER
read_file_tail = _read_file_tail
png_late_metadata = _png_late_metadata
riff_late_metadata = _riff_late_metadata
gif_late_metadata = _gif_late_metadata
gif_extension_metadata = _gif_extension_metadata
exif_text = _exif_text
