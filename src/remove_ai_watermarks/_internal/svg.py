"""Deterministic SVG provenance inspection and lossless metadata stripping.

Handles the three deterministic SVG provenance layers without ML or pixel
dependencies:

1. **C2PA 2.x Appendix A.3.3** (``<metadata><c2pa:manifest>`` Base64 JUMBF
   manifests, including arbitrary namespace prefixes bound to
   ``http://c2pa.org/manifest`` and namespaced ``<ns0:svg>`` roots where
   ``c2pa-rs 0.91`` fails to parse).
2. **SVG ``<metadata>`` XMP / RDF / IPTC / TC260 / remote C2PA**:
   ``Iptc4xmpExt:DigitalSourceType`` AI values, IPTC 2025.1 AI disclosure
   fields (``AISystemUsed``, ``AISystemVersionUsed``, ``AIPromptInformation``,
   ``AIPromptWriterName``), China TC260 ``AIGC`` labels, C2PA remote manifest
   pointers (``dcterms:provenance``), and AI generator tags
   (``xmp:CreatorTool``, ``dc:creator``, ``dc:description``,
   ``photoshop:Credit``, ``pdf:Producer``) while preserving standard non-AI
   metadata under ``keep_standard=True`` and never stripping accessibility
   ``<title>`` or ``<desc>`` elements.
3. **Embedded base64 rasters (and single-level nested SVGs)** across
   ``<image>`` / ``<feImage>`` ``href``/``xlink:href``, CSS ``url(...)`` in
   ``<style>`` blocks and inline ``style`` attributes, and ``<foreignObject>``
   ``<img src=...>``, covering JPEG, PNG, WebP, GIF, AVIF, HEIC/HEIF, JXL, and
   TIFF via the same lossless container walkers as standalone files.
"""

from __future__ import annotations

import base64
import binascii
import functools
import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from remove_ai_watermarks._internal.c2pa import (
    c2pa_info_from_manifest_store,
    markers_claim_ai,
    parse_c2pa_chunk,
    read_manifest_store_json,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

log = logging.getLogger(__name__)

C2PA_SVG_NAMESPACE = "http://c2pa.org/manifest"
_C2PA_SVG_NAMESPACE_RE = re.escape(C2PA_SVG_NAMESPACE)

SVG_EMBEDDED_RASTER_PIXEL_CAVEAT = (
    "Metadata stripping does not remove pixel-level watermarks (such as Google SynthID, "
    "Adobe TrustMark, Microsoft InvisMark, or visible corner logos) inside embedded SVG raster layers."
)

C2PA_TEXT_MARKER_KEYS: tuple[str, ...] = (
    "issuer",
    "ai_tool",
    "source_type",
    "claim_generator",
    "soft_binding",
    "synthid_watermark",
)

SVG_SIGNAL_NAMES: frozenset[str] = frozenset(
    {
        "svg_c2pa_manifest",
        "svg_xmp_ai_metadata",
        "svg_embedded_raster_metadata",
    }
)

_SVG_ROOT_RE = re.compile(r"[<:]svg(?:\s|/|>|$)", re.IGNORECASE)
_DATA_IMAGE_URI_HINT_RE = re.compile(r"data:image/", re.IGNORECASE)
_C2PA_MANIFEST_HINT_RE = re.compile(r"<(?:[A-Za-z_][\w.-]*:)?manifest\b", re.IGNORECASE)
_SVG_METADATA_HINT_RE = re.compile(r"<(?:[A-Za-z_][\w.-]*:)?metadata\b", re.IGNORECASE)
_SVG_METADATA_BLOCK_RE = re.compile(
    r"(?P<indent>[ \t]*)<(?P<tag>(?:[A-Za-z_][\w.-]*:)?metadata)\b(?P<attrs>[^>]*)>"
    r"(?P<body>[\s\S]*?)</(?P=tag)\s*>(?P<trail>[ \t]*(?:\r\n|\n))?",
    re.IGNORECASE,
)
_XMLNS_C2PA_RE = re.compile(
    rf"""\bxmlns:(?P<prefix>[A-Za-z_][\w.-]*)\s*=\s*(?P<q>["']){_C2PA_SVG_NAMESPACE_RE}(?P=q)""",
    re.IGNORECASE,
)

# Embedded raster & SVG data-URI matchers
_RASTER_EXT_BY_SUBTYPE: dict[str, str] = {
    "jpeg": ".jpg",
    "jpg": ".jpg",
    "png": ".png",
    "webp": ".webp",
    "gif": ".gif",
    "avif": ".avif",
    "heic": ".heic",
    "heif": ".heif",
    "jxl": ".jxl",
    "tiff": ".tiff",
    "tif": ".tiff",
}
_RASTER_SUBTYPES = rf"(?:{'|'.join(_RASTER_EXT_BY_SUBTYPE)}|svg\+xml)"
_SVG_IMAGE_ELEMENT_RE = re.compile(
    r"<(?:[A-Za-z_][\w.-]*:)?(?:image|feImage)\b[^<>\"']*(?:(?:\"[^\"]*\"|'[^']*')[^<>\"']*)*>",
    re.IGNORECASE,
)
_SVG_DATA_URI_HREF_RE = re.compile(
    rf"(?P<prefix>\b(?:xlink:)?href\s*=\s*(?P<quote>[\"'])data:image/"
    rf"(?P<subtype>{_RASTER_SUBTYPES})(?:;[^;,\"'\s]*)*;base64,)"
    r"(?P<payload>[^\"']+)"
    r"(?P=quote)",
    re.IGNORECASE,
)
_SVG_STYLE_BLOCK_RE = re.compile(
    r"<(?P<tag>(?:[A-Za-z_][\w.-]*:)?style)\b[^>]*>[\s\S]*?</(?P=tag)\s*>",
    re.IGNORECASE,
)
_SVG_INLINE_STYLE_ATTR_RE = re.compile(
    r"""\bstyle\s*=\s*(?:"[^"]*data:image/[^"]*"|'[^']*data:image/[^']*')""",
    re.IGNORECASE,
)
_CSS_DATA_URI_URL_RE = re.compile(
    rf"(?P<prefix>url\(\s*(?P<quote>[\"']?)data:image/"
    rf"(?P<subtype>{_RASTER_SUBTYPES})(?:;[^;,\"'\s)]*)*;base64,)"
    r"(?P<payload>[^\"')]+)"
    r"(?P=quote)(?P<suffix>\s*\))",
    re.IGNORECASE,
)
_SVG_FOREIGN_OBJECT_RE = re.compile(
    r"<(?P<tag>(?:[A-Za-z_][\w.-]*:)?foreignObject)\b[^>]*>[\s\S]*?</(?P=tag)\s*>",
    re.IGNORECASE,
)
_HTML_IMG_ELEMENT_RE = re.compile(
    r"<img\b[^<>\"']*(?:(?:\"[^\"]*\"|'[^']*')[^<>\"']*)*>",
    re.IGNORECASE,
)
_HTML_IMG_DATA_URI_SRC_RE = re.compile(
    rf"(?P<prefix>\bsrc\s*=\s*(?P<quote>[\"'])data:image/"
    rf"(?P<subtype>{_RASTER_SUBTYPES})(?:;[^;,\"'\s]*)*;base64,)"
    r"(?P<payload>[^\"']+)"
    r"(?P=quote)",
    re.IGNORECASE,
)


def _compile_xmp_pair(qname_pattern: str) -> tuple[re.Pattern[str], re.Pattern[str]]:
    """Compile matching element and attribute XMP patterns for ``qname_pattern``."""
    elem = re.compile(
        rf"[ \t]*<(?P<tag>{qname_pattern})\b[^>]*>(?P<val>[\s\S]*?)</(?P=tag)\s*>[ \t]*(?:\r\n|\n)?",
        re.IGNORECASE,
    )
    attr = re.compile(
        rf"""\s+\b(?:{qname_pattern})\s*=\s*(?P<q>["'])(?P<val>[^"']+)(?P=q)""",
        re.IGNORECASE,
    )
    return elem, attr


# XMP / RDF / IPTC / TC260 patterns inside <metadata>
_XMP_REMOTE_C2PA_ELEM_RE, _XMP_REMOTE_C2PA_ATTR_RE = _compile_xmp_pair(r"(?:[A-Za-z_][\w.-]*:)?provenance")
_XMP_DST_ELEM_RE, _XMP_DST_ATTR_RE = _compile_xmp_pair(r"(?:[A-Za-z_][\w.-]*:)?DigitalSourceType")
_XMP_TC260_ELEM_RE, _XMP_TC260_ATTR_RE = _compile_xmp_pair(r"(?:TC260|tc260):AIGC")
_XMP_GENERATOR_ELEM_RE, _XMP_GENERATOR_ATTR_RE = _compile_xmp_pair(
    r"xmp:CreatorTool|dc:creator|dc:description|photoshop:Credit|pdf:Producer"
)


@functools.lru_cache(maxsize=1)
def _xmp_iptc_ai_pair() -> tuple[re.Pattern[str], re.Pattern[str]]:
    """Derive IPTC 2025.1 AI disclosure XMP patterns lazily from ``metadata.IPTC_AI_FIELD_MARKERS``."""
    from remove_ai_watermarks.metadata import IPTC_AI_FIELD_MARKERS

    names = "|".join(re.escape(marker.decode("ascii")) for marker in IPTC_AI_FIELD_MARKERS)
    return _compile_xmp_pair(rf"(?:[A-Za-z_][\w.-]*:)?(?:{names})")


_XML_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_EMPTY_RDF_DESC_RE = re.compile(
    r"""[ \t]*<rdf:Description\b(?P<attrs>[^>]*?)(?:/[ \t]*>|>\s*</rdf:Description\s*>)[ \t]*(?:\r\n|\n)?""",
    re.IGNORECASE,
)
_EMPTY_RDF_WRAPPER_RE = re.compile(
    r"""[ \t]*<(?P<tag>rdf:RDF|x:xmpmeta)\b[^>]*>\s*</(?P=tag)\s*>[ \t]*(?:\r\n|\n)?""",
    re.IGNORECASE,
)
_EMPTY_XPACKET_RE = re.compile(
    r"""[ \t]*<\?xpacket\s+begin=[^>]*\?>\s*<\?xpacket\s+end=[^>]*\?>[ \t]*(?:\r\n|\n)?""",
    re.IGNORECASE,
)
_RDF_ATTR_NAME_RE = re.compile(r"""\b([A-Za-z_][\w.-]*(?::[A-Za-z_][\w.-]*)?)\s*=""")


def has_svg_root(text: str) -> bool:
    """Return True when ``text`` contains an SVG root or namespaced ``svg`` tag."""
    return _SVG_ROOT_RE.search(text) is not None


def _decode_base64_payload(payload: str) -> bytes | None:
    """Decode a base64 payload, skipping whitespace compaction on the common clean path."""
    try:
        return base64.b64decode(payload, validate=True)
    except (ValueError, binascii.Error):
        compact = "".join(payload.split())
        if not compact:
            return None
        try:
            return base64.b64decode(compact, validate=True)
        except (ValueError, binascii.Error):
            return None


def _splice_replacements(text: str, edits: list[tuple[int, int, str]]) -> str:
    """Apply non-overlapping, sorted ``(start, end, replacement)`` edits in one pass."""
    if not edits:
        return text
    parts: list[str] = []
    cursor = 0
    for start, end, replacement in edits:
        if start > cursor:
            parts.append(text[cursor:start])
        if replacement:
            parts.append(replacement)
        cursor = end
    if cursor < len(text):
        parts.append(text[cursor:])
    return "".join(parts)


def _has_inline_style_data_uri(text: str) -> bool:
    """Fast pre-check for ``style="..."``/``style='...'`` containing ``data:image/`` via ``str.find("=")``."""
    pos = 0
    n = len(text)
    while True:
        eq = text.find("=", pos)
        if eq == -1:
            return False
        pos = eq + 1
        end = eq
        while end > 0 and text[end - 1] in " \t\r\n":
            end -= 1
        if end < 5 or text[end - 5 : end].lower() != "style":
            continue
        if end > 5 and (text[end - 6].isalnum() or text[end - 6] == "_"):
            continue
        start = eq + 1
        while start < n and text[start] in " \t\r\n":
            start += 1
        if start >= n or text[start] not in ("'", '"'):
            continue
        close = text.find(text[start], start + 1)
        if close == -1:
            continue
        if _DATA_IMAGE_URI_HINT_RE.search(text, start + 1, close) is not None:
            return True
        pos = close + 1


def _empty_str_dict() -> dict[str, str]:
    return {}


def _empty_any_dict() -> dict[str, Any]:
    return {}


@dataclass(frozen=True)
class SvgProvenanceResult:
    """Normalized deterministic SVG provenance findings and scrub outcomes."""

    signals: tuple[str, ...] = ()
    markers: dict[str, str] = field(default_factory=_empty_str_dict)
    c2pa_info: dict[str, Any] = field(default_factory=_empty_any_dict)
    asserts_ai: bool = False
    embedded_raster_count: int = 0
    embedded_raster_formats: tuple[str, ...] = ()
    platform_hint: str | None = None
    caveats: tuple[str, ...] = ()
    surviving_markers: dict[str, str] = field(default_factory=_empty_str_dict)
    c2pa_manifest_count: int = 0
    has_metadata_block: bool = False


@dataclass(frozen=True)
class _SvgEmbeddedRasterResult:
    cleaned: str
    total_raster_count: int = 0
    ai_raster_count: int = 0
    formats: tuple[str, ...] = ()
    c2pa_info: dict[str, Any] = field(default_factory=_empty_any_dict)
    embedded_markers: dict[str, str] = field(default_factory=_empty_str_dict)
    surviving_markers: dict[str, str] = field(default_factory=_empty_str_dict)
    asserts_ai: bool = False


def _c2pa_manifest_pattern(prefixes: set[str]) -> re.Pattern[str]:
    prefix_alt = "|".join(sorted((re.escape(p) for p in prefixes), key=len, reverse=True))
    return re.compile(
        rf"(?P<indent>[ \t]*)<"
        rf"(?:(?P<ptag>(?:{prefix_alt}):manifest)\b[^>]*>(?P<pbody>[\s\S]*?)</(?P=ptag)\s*>"
        rf"|(?P<stag>(?:{prefix_alt}):manifest)\b[^>]*/>"
        rf"|(?P<dtag>manifest)\b[^>]*\bxmlns\s*=\s*(?P<dq>[\"']){_C2PA_SVG_NAMESPACE_RE}(?P=dq)[^>]*>"
        rf"(?P<dbody>[\s\S]*?)</(?P=dtag)\s*>"
        rf"|manifest\b[^>]*\bxmlns\s*=\s*(?P<sdq>[\"']){_C2PA_SVG_NAMESPACE_RE}(?P=sdq)[^>]*/>"
        rf")(?P<trail>[ \t]*(?:\r\n|\n))?",
        re.IGNORECASE,
    )


def _collect_c2pa_prefixes(text: str) -> set[str]:
    prefixes = {"c2pa"}
    for m in _XMLNS_C2PA_RE.finditer(text):
        prefixes.add(m.group("prefix"))
    return prefixes


def _remove_unused_c2pa_xmlns(text: str, prefixes: set[str]) -> str:
    for prefix in sorted(prefixes):
        # Keep the namespace declaration if any element/attribute still uses ``prefix:``.
        if re.search(rf"(?:<|\s){re.escape(prefix)}:[A-Za-z_]", text):
            continue
        text = re.sub(
            rf"""[ \t]+xmlns:{re.escape(prefix)}\s*=\s*(?P<q>["']){_C2PA_SVG_NAMESPACE_RE}(?P=q)""",
            "",
            text,
            flags=re.IGNORECASE,
        )
    return text


def _strip_empty_metadata_wrappers(text: str) -> str:
    return _SVG_METADATA_BLOCK_RE.sub(lambda m: m.group(0) if m.group("body").strip() else "", text)


def raster_suffix_for_subtype(subtype: str) -> str | None:
    """Return the canonical file suffix for an embedded SVG raster MIME subtype."""
    return _RASTER_EXT_BY_SUBTYPE.get(subtype.lower())


def _parse_svg_c2pa_matches(matches: Iterable[re.Match[str]]) -> dict[str, Any]:
    """Parse the first base64 JUMBF payload across matched C2PA Appendix A.3.3 elements."""
    for m in matches:
        body = (m.group("pbody") or m.group("dbody") or "").strip()
        if not body:
            continue
        raw = _decode_base64_payload(body)
        if raw:
            parsed: dict[str, Any] = {}
            parse_c2pa_chunk(raw, parsed)
            if parsed:
                return parsed
    return {}


def extract_svg_c2pa_info(text: str) -> dict[str, Any]:
    """Extract C2PA Appendix A.3.3 manifest metadata directly from SVG text."""
    if _C2PA_MANIFEST_HINT_RE.search(text) is None:
        return {}
    prefixes = _collect_c2pa_prefixes(text)
    pattern = _c2pa_manifest_pattern(prefixes)
    return _parse_svg_c2pa_matches(pattern.finditer(text))


def _strip_svg_c2pa_manifests(
    text: str,
    *,
    source: Path | None,
    strip: bool,
) -> tuple[str, int, dict[str, Any], dict[str, str]]:
    """Inspect and optionally strip C2PA Appendix A.3.3 ``<c2pa:manifest>`` elements."""
    if _C2PA_MANIFEST_HINT_RE.search(text) is None:
        return text, 0, {}, {}
    prefixes = _collect_c2pa_prefixes(text)
    pattern = _c2pa_manifest_pattern(prefixes)
    matches = list(pattern.finditer(text))
    if not matches:
        return text, 0, {}, {}

    c2pa_info: dict[str, Any] = {}
    if source is not None and source.suffix.lower() == ".svg" and source.is_file():
        store = read_manifest_store_json(source)
        if store is not None:
            c2pa_info = c2pa_info_from_manifest_store(store)

    if not c2pa_info:
        c2pa_info = _parse_svg_c2pa_matches(matches)

    if not strip:
        return text, len(matches), c2pa_info, {}

    cleaned = _splice_replacements(text, [(m.start(), m.end(), "") for m in matches])
    cleaned = _strip_empty_metadata_wrappers(cleaned)
    cleaned = _remove_unused_c2pa_xmlns(cleaned, prefixes)

    surviving: dict[str, str] = {}
    if pattern.search(cleaned) is not None:
        surviving["svg_c2pa_manifest"] = "C2PA SVG manifest element survived stripping"
    return cleaned, len(matches), c2pa_info, surviving


def _rdf_description_has_only_boilerplate_attrs(attrs: str) -> bool:
    for name in _RDF_ATTR_NAME_RE.findall(attrs):
        low = name.lower()
        if low == "rdf:about" or low == "xmlns" or low.startswith("xmlns:"):
            continue
        return False
    return True


def _prune_empty_xmp_wrappers(body: str) -> str:
    prev = None
    cur = body
    while cur != prev:
        prev = cur
        cur = _EMPTY_RDF_DESC_RE.sub(
            lambda m: "" if _rdf_description_has_only_boilerplate_attrs(m.group("attrs")) else m.group(0),
            cur,
        )
        cur = _EMPTY_RDF_WRAPPER_RE.sub("", cur)
        cur = _EMPTY_XPACKET_RE.sub("", cur)
    return cur


def _strip_svg_xmp_metadata(
    text: str,
    *,
    keep_standard: bool,
    strip: bool,
) -> tuple[str, dict[str, str], str | None, bool, bool]:
    """Inspect and surgically strip AI XMP/IPTC/TC260/remote-C2PA inside SVG ``<metadata>``.

    Returns ``(cleaned_text, markers, platform_hint, asserts_ai, has_metadata_block)``.
    """
    if _SVG_METADATA_HINT_RE.search(text) is None:
        return text, {}, None, False, False
    blocks = list(_SVG_METADATA_BLOCK_RE.finditer(text))
    if not blocks:
        return text, {}, None, False, False

    from remove_ai_watermarks.metadata import (
        AIGC_MARKERS,
        IPTC_AI_FIELD_MARKERS,
        IPTC_AI_MARKERS,
        aigc_label_from_metadata,
        iptc_ai_system_in,
        is_ai_value,
        platform_from_container_metadata,
    )

    markers: dict[str, str] = {}
    platform_hint: str | None = None
    asserts_ai = False
    edits: list[tuple[int, int, str]] = []

    for block_match in blocks:
        body = block_match.group("body")
        body_bytes = body.encode("utf-8", "replace")
        block_has_ai = False
        new_body = body

        # 1. C2PA remote manifest URL (dcterms:provenance in XMP / xpacket)
        def _check_remote(m: re.Match[str]) -> str:
            nonlocal block_has_ai
            val = _XML_TAG_STRIP_RE.sub("", m.group("val")).strip()
            if val and (
                "c2pa" in val.lower()
                or "contentcredentials" in val.lower()
                or "manifest" in val.lower()
                or val.startswith(("http://", "https://"))
            ):
                markers.setdefault("svg_c2pa_remote_manifest", f"C2PA remote manifest URL ({val[:120]})")
                block_has_ai = True
                return "" if strip else m.group(0)
            return m.group(0)

        new_body = _XMP_REMOTE_C2PA_ELEM_RE.sub(_check_remote, new_body)
        new_body = _XMP_REMOTE_C2PA_ATTR_RE.sub(_check_remote, new_body)

        # 2. IPTC DigitalSourceType (trainedAlgorithmicMedia / compositeSynthetic / compositeWith*)
        if any(m in body_bytes for m in IPTC_AI_MARKERS):

            def _check_dst(m: re.Match[str]) -> str:
                nonlocal block_has_ai, asserts_ai
                val = _XML_TAG_STRIP_RE.sub("", m.group("val")).strip()
                if any(marker in val.encode("utf-8", "replace") for marker in IPTC_AI_MARKERS):
                    block_has_ai = True
                    asserts_ai = True
                    markers.setdefault("svg_iptc_digital_source_type", f"IPTC digitalSourceType ({val})")
                    return "" if strip else m.group(0)
                return m.group(0)

            new_body = _XMP_DST_ELEM_RE.sub(_check_dst, new_body)
            new_body = _XMP_DST_ATTR_RE.sub(_check_dst, new_body)

        # 3. IPTC 2025.1 AI disclosure fields (AISystemUsed, AIPromptInformation, etc.)
        if any(m in body_bytes for m in IPTC_AI_FIELD_MARKERS):
            block_has_ai = True
            asserts_ai = True
            system = iptc_ai_system_in(body_bytes)
            markers.setdefault(
                "svg_iptc_ai_system",
                f"IPTC 2025.1 AI disclosure ({system})" if system else "IPTC 2025.1 AI disclosure",
            )
            if system and system != "fields present" and platform_hint is None:
                platform_hint = f"{system} (IPTC AISystemUsed)"
            if strip:
                iptc_elem_re, iptc_attr_re = _xmp_iptc_ai_pair()
                new_body = iptc_elem_re.sub("", new_body)
                new_body = iptc_attr_re.sub("", new_body)

        # 4. China TC260 AIGC label inside XMP/metadata
        if any(m in body_bytes for m in AIGC_MARKERS):
            block_has_ai = True
            asserts_ai = True
            parsed_aigc = aigc_label_from_metadata(body_bytes, ())
            producer = (parsed_aigc or {}).get("ContentProducer", "")
            markers.setdefault(
                "svg_aigc_label",
                f"China AIGC label (TC260){f'; producer {producer}' if producer else ''}",
            )
            if parsed_aigc and platform_hint is None:
                aigc_meta = {"aigc_label": markers["svg_aigc_label"]}
                if producer:
                    aigc_meta["aigc_producer"] = producer
                platform_hint = platform_from_container_metadata(aigc_meta)
            if strip:
                new_body = _XMP_TC260_ELEM_RE.sub("", new_body)
                new_body = _XMP_TC260_ATTR_RE.sub("", new_body)
                if "TC260:" not in new_body and "tc260:" not in new_body:
                    new_body = re.sub(
                        r"""[ \t]+xmlns:(?:TC260|tc260)\s*=\s*(?P<q>["'])[^"']+(?P=q)""",
                        "",
                        new_body,
                    )

        # 5. XMP AI generator tags (xmp:CreatorTool, dc:creator, dc:description, photoshop:Credit, pdf:Producer)
        def _check_gen(m: re.Match[str]) -> str:
            nonlocal block_has_ai, asserts_ai, platform_hint
            val = " ".join(_XML_TAG_STRIP_RE.sub(" ", m.group("val")).split())
            if val and is_ai_value(val):
                block_has_ai = True
                asserts_ai = True
                markers.setdefault("svg_xmp_generator", f"Embedded generator tag: {val}")
                if platform_hint is None:
                    platform_hint = (
                        platform_from_container_metadata({"exif_generator": val}) or f"{val} (embedded generator tag)"
                    )
                return "" if strip else m.group(0)
            return m.group(0)

        new_body = _XMP_GENERATOR_ELEM_RE.sub(_check_gen, new_body)
        new_body = _XMP_GENERATOR_ATTR_RE.sub(_check_gen, new_body)

        if not strip or not block_has_ai:
            continue
        if not keep_standard:
            edits.append((block_match.start(), block_match.end(), ""))
            continue
        pruned = _prune_empty_xmp_wrappers(new_body)
        if not pruned.strip():
            edits.append((block_match.start(), block_match.end(), ""))
            continue
        indent = block_match.group("indent")
        tag = block_match.group("tag")
        attrs = block_match.group("attrs")
        trail = block_match.group("trail") or ""
        edits.append((block_match.start(), block_match.end(), f"{indent}<{tag}{attrs}>{pruned}</{tag}>{trail}"))

    cleaned = _splice_replacements(text, edits) if strip else text
    return cleaned, markers, platform_hint, asserts_ai, True


def _svg_embedded_marker_dict(
    image_count: int,
    formats: Iterable[str],
    c2pa_info: dict[str, Any],
    embedded_markers: dict[str, str],
) -> dict[str, str]:
    """Build normalized metadata marker entries for SVG embedded raster provenance."""
    fmt_desc = ", ".join(sorted(formats)) or "raster"
    out: dict[str, str] = {"svg_embedded_raster": f"{image_count} embedded {fmt_desc} image(s) with AI metadata"}
    for key, value in embedded_markers.items():
        if key not in C2PA_TEXT_MARKER_KEYS:
            out.setdefault(f"svg_embedded_{key}", value)
    for key in C2PA_TEXT_MARKER_KEYS:
        if key in c2pa_info:
            out[f"c2pa_{key}"] = str(c2pa_info[key])
    return out


def _format_data_uri_replacement(
    match: re.Match[str],
    new_bytes: bytes,
    suffix_group: str | None,
) -> str:
    """Re-encode ``new_bytes`` into ``match`` preserving prefix, quotes, and CSS tail."""
    new_b64 = base64.b64encode(new_bytes).decode("ascii")
    quote = match.group("quote")
    tail = match.group(suffix_group) if suffix_group else ""
    return f"{match.group('prefix')}{new_b64}{quote}{tail}"


def _walk_svg_embedded_data_uris(
    text: str,
    callback: Callable[[re.Match[str], str | None], str | None],
    *,
    mutate: bool,
) -> str:
    """Visit or rewrite every embedded raster/SVG data URI across the four SVG carrier surfaces.

    When ``mutate=True``, callbacks return replacement text when a match changed or
    ``None`` to leave it untouched; all edits are spliced in one final pass so no-op
    runs allocate zero multi-megabyte string copies.
    """
    edits: list[tuple[int, int, str]] = []

    def _visit(match: re.Match[str], suffix_group: str | None) -> None:
        replacement = callback(match, suffix_group)
        if mutate and replacement is not None:
            edits.append((match.start(), match.end(), replacement))

    for outer_re, inner_re, suffix_group in (
        (_SVG_IMAGE_ELEMENT_RE, _SVG_DATA_URI_HREF_RE, None),
        (_SVG_STYLE_BLOCK_RE, _CSS_DATA_URI_URL_RE, "suffix"),
    ):
        for outer_m in outer_re.finditer(text):
            for inner_m in inner_re.finditer(text, outer_m.start(), outer_m.end()):
                _visit(inner_m, suffix_group)
    if _has_inline_style_data_uri(text):
        for attr_m in _SVG_INLINE_STYLE_ATTR_RE.finditer(text):
            for url_m in _CSS_DATA_URI_URL_RE.finditer(text, attr_m.start(), attr_m.end()):
                _visit(url_m, "suffix")
    for fo_m in _SVG_FOREIGN_OBJECT_RE.finditer(text):
        for img_m in _HTML_IMG_ELEMENT_RE.finditer(text, fo_m.start(), fo_m.end()):
            for src_m in _HTML_IMG_DATA_URI_SRC_RE.finditer(text, img_m.start(), img_m.end()):
                _visit(src_m, None)

    if not mutate or not edits:
        return text
    edits.sort(key=lambda item: item[0])
    return _splice_replacements(text, edits)


def transform_svg_embedded_rasters(
    text: str,
    transform: Callable[[bytes, str], bytes | None],
    *,
    _depth: int = 0,
) -> tuple[str, int]:
    """Rewrite embedded base64 rasters in ``text`` via ``transform(raw_bytes, subtype)``.

    ``transform`` returns replacement bytes to re-embed (preserving the original
    data-URI prefix, quotes, and surrounding vector markup), or ``None`` to leave
    the layer untouched. Supports single-level recursion for nested ``svg+xml``.
    """
    if _DATA_IMAGE_URI_HINT_RE.search(text) is None or not has_svg_root(text):
        return text, 0
    replaced_count = 0

    def _rewrite(match: re.Match[str], suffix_group: str | None) -> str | None:
        nonlocal replaced_count
        subtype = match.group("subtype").lower()
        raw = _decode_base64_payload(match.group("payload"))
        if not raw:
            return None
        if subtype == "svg+xml":
            if _depth >= 1:
                return None
            try:
                nested_svg = raw.decode("utf-8")
            except UnicodeDecodeError:
                return None
            nested_out, nested_cnt = transform_svg_embedded_rasters(nested_svg, transform, _depth=_depth + 1)
            if nested_cnt == 0 or nested_out == nested_svg:
                return None
            new_bytes: bytes | None = nested_out.encode("utf-8")
            replaced_count += nested_cnt
        else:
            new_bytes = transform(raw, subtype)
            if new_bytes is None or new_bytes == raw:
                return None
            replaced_count += 1
        return _format_data_uri_replacement(match, new_bytes, suffix_group)

    updated = _walk_svg_embedded_data_uris(text, _rewrite, mutate=True)
    return updated, replaced_count


def _strip_svg_embedded_rasters(
    text: str,
    *,
    keep_standard: bool,
    strip: bool,
    depth: int = 0,
) -> _SvgEmbeddedRasterResult:
    """Inspect and strip AI metadata from base64 rasters (and single-level nested SVGs).

    Scans ``<image>``/``<feImage>`` ``href``/``xlink:href``, CSS ``url(...)`` in
    ``<style>`` blocks and inline ``style`` attributes, and ``<foreignObject>``
    ``<img src=...>``.
    """
    if _DATA_IMAGE_URI_HINT_RE.search(text) is None:
        return _SvgEmbeddedRasterResult(cleaned=text)

    from remove_ai_watermarks.metadata import (
        AIGC_MARKERS,
        IPTC_AI_FIELD_MARKERS,
        IPTC_AI_MARKERS,
        strip_raster_bytes_ai_metadata,
    )

    ai_byte_markers = (*IPTC_AI_MARKERS, *IPTC_AI_FIELD_MARKERS, *AIGC_MARKERS)
    total_raster_count = 0
    image_count = 0
    formats: set[str] = set()
    c2pa_info: dict[str, Any] = {}
    embedded_markers: dict[str, str] = {}
    surviving_count = 0
    surviving_formats: set[str] = set()
    surviving_c2pa: dict[str, Any] = {}
    surviving_embedded: dict[str, str] = {}
    any_asserts_ai = False

    def _scrub_data_uri(match: re.Match[str], suffix_group: str | None = None) -> str | None:
        nonlocal total_raster_count, image_count, surviving_count, any_asserts_ai
        subtype = match.group("subtype").lower()
        raw = _decode_base64_payload(match.group("payload"))
        if not raw:
            return None

        item_surviving: dict[str, str] = {}
        item_c2pa_surviving: dict[str, Any] = {}
        if subtype == "svg+xml":
            if depth >= 1:
                return None
            try:
                nested_svg = raw.decode("utf-8")
            except UnicodeDecodeError:
                return None
            if not has_svg_root(nested_svg):
                return None
            nested_cleaned, nested_res = inspect_and_strip_svg(
                nested_svg,
                keep_standard=keep_standard,
                strip=strip,
                check_embedded_rasters=True,
                _depth=depth + 1,
            )
            total_raster_count += nested_res.embedded_raster_count
            if not nested_res.markers:
                return None
            fmt: str | None = "SVG"
            item_markers = nested_res.markers
            item_c2pa = nested_res.c2pa_info
            item_asserts_ai = nested_res.asserts_ai
            cleaned_bytes = nested_cleaned.encode("utf-8") if strip else raw
            item_surviving = nested_res.surviving_markers
        else:
            cleaned_bytes, fmt, item_markers, item_c2pa = strip_raster_bytes_ai_metadata(
                raw,
                keep_standard=keep_standard,
                strip=strip,
            )
            if fmt is not None:
                total_raster_count += 1
            if not item_markers:
                return None
            if any_asserts_ai:
                item_asserts_ai = False
            else:
                merged_str = {**item_markers, **{k: str(v) for k, v in item_c2pa.items()}}
                item_asserts_ai = markers_claim_ai(merged_str) or any(m in raw for m in ai_byte_markers)
            if strip and cleaned_bytes == raw:
                item_surviving = item_markers
                item_c2pa_surviving = item_c2pa

        image_count += 1
        if fmt:
            formats.add(fmt)
        for key, value in item_c2pa.items():
            c2pa_info.setdefault(key, value)
        for key, value in item_markers.items():
            embedded_markers.setdefault(key, value)
        if item_asserts_ai:
            any_asserts_ai = True
        if not strip:
            return None
        if item_surviving or cleaned_bytes == raw:
            surviving_count += 1
            if fmt:
                surviving_formats.add(fmt)
            for key, value in item_c2pa_surviving.items():
                surviving_c2pa.setdefault(key, value)
            for key, value in item_surviving.items():
                surviving_embedded.setdefault(key, value)
            return None

        return _format_data_uri_replacement(match, cleaned_bytes, suffix_group)

    cleaned = _walk_svg_embedded_data_uris(text, _scrub_data_uri, mutate=strip)

    surviving_markers = (
        _svg_embedded_marker_dict(surviving_count, surviving_formats, surviving_c2pa, surviving_embedded)
        if surviving_count > 0
        else {}
    )
    return _SvgEmbeddedRasterResult(
        cleaned=cleaned,
        total_raster_count=total_raster_count,
        ai_raster_count=image_count,
        formats=tuple(sorted(formats)),
        c2pa_info=c2pa_info,
        embedded_markers=embedded_markers,
        surviving_markers=surviving_markers,
        asserts_ai=any_asserts_ai,
    )


def inspect_and_strip_svg(
    text: str,
    *,
    source: Path | None = None,
    keep_standard: bool = True,
    strip: bool = True,
    check_embedded_rasters: bool = True,
    _depth: int = 0,
) -> tuple[str, SvgProvenanceResult]:
    """Run all deterministic SVG provenance inspection and lossless scrubbing passes."""
    if not has_svg_root(text):
        return text, SvgProvenanceResult()

    signals: list[str] = []
    markers: dict[str, str] = {}
    c2pa_info: dict[str, Any] = {}
    surviving_markers: dict[str, str] = {}
    caveats: list[str] = []

    # Pass 1: C2PA 2.x Appendix A.3.3 (<metadata><c2pa:manifest>)
    after_c2pa, c2pa_count, svg_c2pa_info, c2pa_surviving = _strip_svg_c2pa_manifests(
        text,
        source=source,
        strip=strip,
    )
    asserts_ai = False
    if c2pa_count > 0:
        signals.append("svg_c2pa_manifest")
        c2pa_desc = str(svg_c2pa_info.get("c2pa_manifest") or f"{c2pa_count} C2PA SVG manifest element(s)")
        markers["svg_c2pa_manifest"] = c2pa_desc
        c2pa_info.update(svg_c2pa_info)
        for key in C2PA_TEXT_MARKER_KEYS:
            if key in svg_c2pa_info:
                markers.setdefault(f"c2pa_{key}", str(svg_c2pa_info[key]))
        asserts_ai = markers_claim_ai({k: str(v) for k, v in svg_c2pa_info.items()})
        surviving_markers.update(c2pa_surviving)

    # Pass 2: <metadata> XMP / RDF / IPTC / TC260 / C2PA remote manifest URL
    after_xmp, xmp_markers, platform_hint, xmp_asserts_ai, has_meta_block = _strip_svg_xmp_metadata(
        after_c2pa,
        keep_standard=keep_standard,
        strip=strip,
    )
    if xmp_markers:
        signals.append("svg_xmp_ai_metadata")
        markers.update(xmp_markers)
    asserts_ai = asserts_ai or xmp_asserts_ai

    # Pass 3: Embedded base64 rasters (<image>, <feImage>, CSS url(), <foreignObject><img>)
    total_rasters = 0
    raster_formats: tuple[str, ...] = ()
    if check_embedded_rasters:
        raster_res = _strip_svg_embedded_rasters(
            after_xmp,
            keep_standard=keep_standard,
            strip=strip,
            depth=_depth,
        )
        cleaned = raster_res.cleaned
        total_rasters = raster_res.total_raster_count
        raster_formats = raster_res.formats
        asserts_ai = asserts_ai or raster_res.asserts_ai
        if raster_res.ai_raster_count > 0:
            signals.append("svg_embedded_raster_metadata")
            for k, v in raster_res.c2pa_info.items():
                c2pa_info.setdefault(k, v)
            for k, v in _svg_embedded_marker_dict(
                raster_res.ai_raster_count,
                raster_formats,
                raster_res.c2pa_info,
                raster_res.embedded_markers,
            ).items():
                markers.setdefault(k, v)
            if platform_hint is None:
                from remove_ai_watermarks.metadata import platform_from_container_metadata

                platform_hint = platform_from_container_metadata(raster_res.embedded_markers)
        surviving_markers.update(raster_res.surviving_markers)
    else:
        cleaned = after_xmp

    if total_rasters > 0 and (signals or c2pa_info):
        caveats.append(SVG_EMBEDDED_RASTER_PIXEL_CAVEAT)

    return (
        cleaned,
        SvgProvenanceResult(
            signals=tuple(signals),
            markers=markers,
            c2pa_info=c2pa_info,
            asserts_ai=asserts_ai,
            embedded_raster_count=total_rasters,
            embedded_raster_formats=raster_formats,
            platform_hint=platform_hint,
            caveats=tuple(caveats),
            surviving_markers=surviving_markers,
            c2pa_manifest_count=c2pa_count,
            has_metadata_block=has_meta_block or c2pa_count > 0,
        ),
    )


def collect_svg_provenance_record(image_path: Path) -> dict[str, Any]:
    """Return a compact, JSON-safe SVG provenance summary for portable metadata records."""
    from remove_ai_watermarks.text import identify_text

    text_report = identify_text(image_path)
    return {
        "is_ai_generated": text_report.is_ai_generated,
        "platform": text_report.platform,
        "confidence": text_report.confidence,
        "signals": list(text_report.signals),
        "metadata_markers": dict(text_report.metadata_markers),
        "c2pa_info": dict(text_report.c2pa_info),
        "caveats": list(text_report.caveats),
    }


def summarize_svg_for_forensics(text: str, *, source: Path | None = None) -> dict[str, Any]:
    """Return a compact, deterministic SVG provenance summary for forensic metadata records."""
    _, res = inspect_and_strip_svg(text, source=source, strip=False, check_embedded_rasters=True)
    summary: dict[str, Any] = {
        "has_metadata_block": res.has_metadata_block,
        "c2pa_manifest_elements": res.c2pa_manifest_count,
        "embedded_raster_count": res.embedded_raster_count,
        "embedded_raster_formats": list(res.embedded_raster_formats),
        "signals": list(res.signals),
        "markers": dict(res.markers),
    }
    if res.c2pa_info:
        summary["c2pa_info"] = dict(res.c2pa_info)
    return summary
