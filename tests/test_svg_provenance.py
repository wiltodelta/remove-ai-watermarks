"""Tests for SVG provenance identification, lossless metadata scrubbing, and forensics."""

from __future__ import annotations

import base64
import io
import json
import struct
from pathlib import Path

import pytest
from click.testing import CliRunner
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from remove_ai_watermarks._internal.svg import SVG_EMBEDDED_RASTER_PIXEL_CAVEAT
from remove_ai_watermarks.cli import main
from remove_ai_watermarks.forensic_metadata import collect_forensic_metadata, sniff_format
from remove_ai_watermarks.identify import identify
from remove_ai_watermarks.metadata import (
    C2PA_UUID,
    get_ai_metadata,
    has_ai_metadata,
    strip_and_verify,
)
from remove_ai_watermarks.text import identify_text, remove_text_metadata

ROOT = Path(__file__).resolve().parents[1]
CAPTURES_2026_12 = ROOT / "data" / "captures" / "2026-12-svg"

SYNTHETIC_JUMBF = (
    b"jumbc2pa\x00\x00\x00\x01"
    b"http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
    b"OpenAI ChatGPT 20261228120000Z"
)


def _make_jpeg_with_c2pa(payload: bytes) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 12), (120, 160, 200)).save(buf, format="JPEG", quality=92)
    base = buf.getvalue()
    seg = b"\xff\xeb" + struct.pack(">H", len(payload) + 2) + payload
    return base[:2] + seg + base[2:]


def _make_png_with_ai_params(params: str = "a mug\nSteps: 20, Sampler: Euler") -> bytes:
    info = PngInfo()
    info.add_text("parameters", params)
    buf = io.BytesIO()
    Image.new("RGBA", (12, 12), (40, 80, 120, 255)).save(buf, format="PNG", pnginfo=info)
    return buf.getvalue()


def _make_avif_with_c2pa(payload: bytes) -> bytes:
    """Build a minimal valid ISOBMFF AVIF container carrying a C2PA UUID box."""
    ftyp_body = b"avif\x00\x00\x00\x00avifmif1"
    ftyp = struct.pack(">I4s", 8 + len(ftyp_body), b"ftyp") + ftyp_body
    uuid_body = C2PA_UUID + payload
    uuid_box = struct.pack(">I4s", 8 + len(uuid_body), b"uuid") + uuid_body
    mdat_body = b"\x00" * 16
    mdat = struct.pack(">I4s", 8 + len(mdat_body), b"mdat") + mdat_body
    return ftyp + uuid_box + mdat


# ── Live 2026-12 provider captures ──────────────────────────────────────────


def test_live_recraft_v4_1_vector_c2pa_a33_unified_detect_and_strip(tmp_path: Path) -> None:
    """Real Recraft V4.1 Vector SVG carries signed C2PA A.3.3; all APIs detect and strip it."""
    src = CAPTURES_2026_12 / "higgsfield" / "recraft-v4-1-vector.svg"
    assert src.is_file()

    rep_id = identify(src)
    rep_tx = identify_text(src)
    assert rep_id.is_ai_generated is True
    assert rep_id.confidence == "high"
    assert rep_id.platform == "Recraft"
    assert rep_id.ai_source_kind == "generated"
    assert rep_id.c2pa_validation is not None
    assert rep_id.c2pa_validation["integrity"] == "valid"

    assert rep_tx.is_ai_generated is True
    assert rep_tx.confidence == "high"
    assert rep_tx.platform == "Recraft"
    assert rep_tx.has_ai_metadata is True
    assert "svg_c2pa_manifest" in rep_tx.signals
    assert has_ai_metadata(src) is True
    assert "svg_c2pa_manifest" in get_ai_metadata(src)

    out = tmp_path / "recraft_clean.svg"
    _, leftover = strip_and_verify(src, out)
    assert leftover == {}
    cleaned = out.read_text(encoding="utf-8")
    assert "c2pa:manifest" not in cleaned
    assert "http://c2pa.org/manifest" not in cleaned
    assert "<metadata>" not in cleaned
    assert "<path " in cleaned

    after_id = identify(out)
    after_tx = identify_text(out)
    assert after_id.is_ai_generated is None
    assert after_id.signals == []
    assert after_tx.has_ai_metadata is False
    assert has_ai_metadata(out) is False


def test_live_claude_artifact_svg_neutral_c2pa_signer_and_strip(tmp_path: Path) -> None:
    """Real Claude Artifact SVG has EOF C2PA 2.4 A.3.3 neutral signer; stripped cleanly without false AI claim."""
    src = CAPTURES_2026_12 / "claude-web" / "sonnet-5-6-artifact-coffee-mug.svg"
    assert src.is_file()

    rep_id = identify(src)
    rep_tx = identify_text(src)
    assert rep_id.is_ai_generated is None
    assert rep_id.platform == "Anthropic Claude (C2PA signer)"
    assert rep_id.c2pa_validation is not None
    assert rep_id.c2pa_validation["integrity"] == "valid"

    assert rep_tx.is_ai_generated is None
    assert rep_tx.platform == "Anthropic Claude (C2PA signer)"
    assert rep_tx.has_ai_metadata is True
    assert "svg_c2pa_manifest" in rep_tx.signals
    assert has_ai_metadata(src) is True

    out = tmp_path / "claude_clean.svg"
    _, leftover = strip_and_verify(src, out)
    assert leftover == {}
    cleaned = out.read_text(encoding="utf-8")
    assert "c2pa:manifest" not in cleaned
    assert "http://c2pa.org/manifest" not in cleaned
    assert "<title>Ceramic coffee mug</title>" in cleaned
    assert has_ai_metadata(out) is False
    assert identify(out).signals == []


def test_live_higgsfield_nano_banana_3_ns0_svg_unified_and_pixel_caveat(tmp_path: Path) -> None:
    """Real Higgsfield Nano Banana 3 <ns0:svg> is detected by both identify() and identify_text() with pixel caveat."""
    src = CAPTURES_2026_12 / "higgsfield" / "nano-banana-3.svg"
    assert src.is_file()

    rep_id = identify(src)
    rep_tx = identify_text(src)
    assert rep_id.is_ai_generated is True
    assert rep_id.confidence == "high"
    assert rep_id.platform == "Google (Gemini / Imagen)"
    assert any(s.name == "svg_embedded_raster_metadata" for s in rep_id.signals)
    assert any("SynthID" in w for w in rep_id.watermarks)
    assert SVG_EMBEDDED_RASTER_PIXEL_CAVEAT in rep_id.caveats
    assert not any("pixels could not be decoded" in c for c in rep_id.caveats)

    assert rep_tx.is_ai_generated is True
    assert rep_tx.platform == "Google (Gemini / Imagen)"
    assert SVG_EMBEDDED_RASTER_PIXEL_CAVEAT in rep_tx.caveats

    out = tmp_path / "nb3_clean.svg"
    _, leftover = strip_and_verify(src, out)
    assert leftover == {}
    assert identify(out).is_ai_generated is None
    assert has_ai_metadata(out) is False
    assert "<ns0:svg" in out.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "rel_path",
    [
        "openai-api/gpt-image-2-6-flare.svg",
        "openai-api/code-interpreter-mug.svg",
        "higgsfield/gpt-image-2-6.svg",
        "higgsfield/ideogram-vector.svg",
    ],
)
def test_live_bare_vector_captures_have_no_false_positives(rel_path: str) -> None:
    """Bare native SVG outputs report unknown/no metadata without errors."""
    src = CAPTURES_2026_12 / rel_path
    assert src.is_file()
    assert identify(src).is_ai_generated is None
    assert identify_text(src).has_ai_metadata is False
    assert has_ai_metadata(src) is False
    fm = collect_forensic_metadata(src)
    assert fm["content_format"] == "svg"
    assert fm["svg"]["signals"] == []


# ── C2PA Appendix A.3.3 synthetic edge cases ────────────────────────────────


def test_svg_c2pa_a33_custom_prefix_default_ns_and_crlf_preserved() -> None:
    """Supports custom prefixes bound to http://c2pa.org/manifest, namespaced roots, and CRLF."""
    b64 = base64.b64encode(SYNTHETIC_JUMBF).decode("ascii")
    svg = (
        '<?xml version="1.0" encoding="UTF-8"?>\r\n'
        '<ns0:svg xmlns:ns0="http://www.w3.org/2000/svg" xmlns:prov="http://c2pa.org/manifest">\r\n'
        "  <ns0:metadata>\r\n"
        f"    <prov:manifest>{b64}</prov:manifest>\r\n"
        "  </ns0:metadata>\r\n"
        '  <ns0:rect width="10" height="10"/>\r\n'
        "</ns0:svg>\r\n"
    )
    rep = identify_text(svg)
    assert rep.is_ai_generated is True
    assert "svg_c2pa_manifest" in rep.signals

    res = remove_text_metadata(svg)
    assert res.remaining_markers == {}
    assert "prov:manifest" not in res.cleaned_text
    assert "xmlns:prov" not in res.cleaned_text
    assert "<ns0:metadata>" not in res.cleaned_text
    assert '<ns0:rect width="10" height="10"/>\r\n' in res.cleaned_text
    assert "\r\n" in res.cleaned_text

    # Markdown code fences containing A.3.3 examples are untouched.
    md = f"Spec example:\n```xml\n{svg}```\n"
    assert identify_text(md).has_ai_metadata is False
    assert remove_text_metadata(md).cleaned_text == md


# ── P1: SVG <metadata> XMP / IPTC / TC260 / remote C2PA ────────────────────


def test_svg_xmp_iptc_tc260_and_generator_surgical_strip_preserves_standard() -> None:
    """Strips AI XMP/IPTC/TC260/generator declarations while preserving standard XMP and <title>/<desc>."""
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg">\n'
        "  <title>Accessible Mug Title</title>\n"
        "  <desc>Accessible Mug Description</desc>\n"
        "  <metadata>\n"
        '    <x:xmpmeta xmlns:x="adobe:ns:meta/">\n'
        '      <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"\n'
        '               xmlns:dc="http://purl.org/dc/elements/1.1/"\n'
        '               xmlns:xmp="http://ns.adobe.com/xap/1.0/"\n'
        '               xmlns:iptcExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/"\n'
        '               xmlns:dcterms="http://purl.org/dc/terms/"\n'
        '               xmlns:TC260="https://www.tc260.org.cn/ns/AIGC">\n'
        '        <rdf:Description rdf:about="">\n'
        "          <dc:rights>Copyright 2026 Acme</dc:rights>\n"
        "          <xmp:CreatorTool>Adobe Firefly 3</xmp:CreatorTool>\n"
        "          <iptcExt:DigitalSourceType>http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia</iptcExt:DigitalSourceType>\n"
        "          <iptcExt:AISystemUsed>Adobe Firefly</iptcExt:AISystemUsed>\n"
        '          <TC260:AIGC>{"Label":"1","ContentProducer":"doubao"}</TC260:AIGC>\n'
        "          <dcterms:provenance>https://example.com/manifest.c2pa</dcterms:provenance>\n"
        "        </rdf:Description>\n"
        "      </rdf:RDF>\n"
        "    </x:xmpmeta>\n"
        "  </metadata>\n"
        '  <circle cx="5" cy="5" r="4"/>\n'
        "</svg>\n"
    )

    rep = identify_text(svg)
    assert rep.is_ai_generated is True
    assert rep.confidence == "high"
    assert "svg_xmp_ai_metadata" in rep.signals
    assert "svg_iptc_digital_source_type" in rep.metadata_markers
    assert "svg_iptc_ai_system" in rep.metadata_markers
    assert "svg_aigc_label" in rep.metadata_markers
    assert "svg_xmp_generator" in rep.metadata_markers
    assert "svg_c2pa_remote_manifest" in rep.metadata_markers

    res_keep = remove_text_metadata(svg, keep_standard=True)
    assert res_keep.remaining_markers == {}
    assert "trainedAlgorithmicMedia" not in res_keep.cleaned_text
    assert "AISystemUsed" not in res_keep.cleaned_text
    assert "TC260:AIGC" not in res_keep.cleaned_text
    assert "Adobe Firefly" not in res_keep.cleaned_text
    assert "dcterms:provenance" not in res_keep.cleaned_text
    # Standard copyright and accessibility elements survive keep_standard=True.
    assert "<dc:rights>Copyright 2026 Acme</dc:rights>" in res_keep.cleaned_text
    assert "<title>Accessible Mug Title</title>" in res_keep.cleaned_text
    assert "<desc>Accessible Mug Description</desc>" in res_keep.cleaned_text
    assert identify_text(res_keep.cleaned_text).has_ai_metadata is False

    res_drop = remove_text_metadata(svg, keep_standard=False)
    assert res_drop.remaining_markers == {}
    assert "<metadata>" not in res_drop.cleaned_text
    assert "<title>Accessible Mug Title</title>" in res_drop.cleaned_text


def test_svg_xmp_neutral_editor_and_bare_algorithmic_media_not_flagged() -> None:
    """Neutral Adobe Illustrator XMP and bare IPTC algorithmicMedia do not false-positive."""
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg">\n'
        "  <metadata>\n"
        '    <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"\n'
        '             xmlns:xmp="http://ns.adobe.com/xap/1.0/"\n'
        '             xmlns:iptcExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/">\n'
        '      <rdf:Description rdf:about="">\n'
        "        <xmp:CreatorTool>Adobe Illustrator 29.4</xmp:CreatorTool>\n"
        "        <iptcExt:DigitalSourceType>http://cv.iptc.org/newscodes/digitalsourcetype/algorithmicMedia</iptcExt:DigitalSourceType>\n"
        "      </rdf:Description>\n"
        "    </rdf:RDF>\n"
        "  </metadata>\n"
        "</svg>\n"
    )
    rep = identify_text(svg)
    assert rep.is_ai_generated is None
    assert rep.has_ai_metadata is False
    assert remove_text_metadata(svg).cleaned_text == svg


def test_svg_xmp_empty_metadata_wrapper_collapsed_when_only_ai_fields_present(tmp_path: Path) -> None:
    """When <metadata> holds only AI XMP fields, stripping removes the now-empty wrappers too."""
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg">\n'
        "  <metadata>\n"
        '    <?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
        '    <x:xmpmeta xmlns:x="adobe:ns:meta/">\n'
        '      <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"\n'
        '               xmlns:iptcExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/">\n'
        '        <rdf:Description rdf:about="" iptcExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia"/>\n'
        "      </rdf:RDF>\n"
        "    </x:xmpmeta>\n"
        '    <?xpacket end="w"?>\n'
        "  </metadata>\n"
        '  <rect width="8" height="8"/>\n'
        "</svg>\n"
    )
    src = tmp_path / "only_ai_xmp.svg"
    src.write_text(svg, encoding="utf-8")
    rep = identify(src)
    assert rep.is_ai_generated is True
    assert rep.ai_source_kind == "enhanced"

    res = remove_text_metadata(src)
    assert res.remaining_markers == {}
    assert "<metadata>" not in res.cleaned_text
    assert "xpacket" not in res.cleaned_text
    assert '<rect width="8" height="8"/>' in res.cleaned_text


# ── P2: CSS url(), <foreignObject>, AVIF/HEIF, nested SVG ──────────────────


def test_svg_css_style_inline_style_and_foreign_object_embedded_rasters() -> None:
    """Detects and strips embedded base64 rasters in <style>, inline style=, and <foreignObject><img>."""
    ai_jpg = base64.b64encode(_make_jpeg_with_c2pa(SYNTHETIC_JUMBF)).decode("ascii")
    ai_png = base64.b64encode(_make_png_with_ai_params()).decode("ascii")
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg">\n'
        f'  <style>.bg {{ background-image: url("data:image/jpeg;base64,{ai_jpg}"); }}</style>\n'
        f"  <rect width='10' height='10' style=\"background:url('data:image/png;base64,{ai_png}')\"/>\n"
        "  <foreignObject width='16' height='12'>\n"
        f'    <div xmlns="http://www.w3.org/1999/xhtml"><img src="data:image/jpeg;base64,{ai_jpg}"/></div>\n'
        "  </foreignObject>\n"
        "</svg>\n"
    )

    rep = identify_text(svg)
    assert rep.is_ai_generated is True
    assert "svg_embedded_raster_metadata" in rep.signals
    assert "3 embedded JPEG, PNG image(s)" in rep.metadata_markers["svg_embedded_raster"]
    assert SVG_EMBEDDED_RASTER_PIXEL_CAVEAT in rep.caveats

    res = remove_text_metadata(svg)
    assert res.remaining_markers == {}
    assert ai_jpg not in res.cleaned_text
    assert ai_png not in res.cleaned_text
    assert identify_text(res.cleaned_text).has_ai_metadata is False


def test_svg_embedded_avif_isobmff_and_nested_svg_stripped() -> None:
    """Supports AVIF ISOBMFF embedded rasters and single-level nested data:image/svg+xml."""
    avif_b64 = base64.b64encode(_make_avif_with_c2pa(SYNTHETIC_JUMBF)).decode("ascii")
    inner_c2pa_b64 = base64.b64encode(SYNTHETIC_JUMBF).decode("ascii")
    inner_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:c2pa="http://c2pa.org/manifest">'
        f"<metadata><c2pa:manifest>{inner_c2pa_b64}</c2pa:manifest></metadata>"
        '<rect width="4" height="4"/>'
        "</svg>"
    )
    nested_b64 = base64.b64encode(inner_svg.encode("utf-8")).decode("ascii")
    outer_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg">\n'
        f'  <image href="data:image/avif;base64,{avif_b64}" width="10" height="10"/>\n'
        f'  <image href="data:image/svg+xml;base64,{nested_b64}" width="4" height="4"/>\n'
        "</svg>\n"
    )

    rep = identify_text(outer_svg)
    assert rep.is_ai_generated is True
    assert "svg_embedded_raster_metadata" in rep.signals
    assert "AVIF" in rep.metadata_markers["svg_embedded_raster"]
    assert "SVG" in rep.metadata_markers["svg_embedded_raster"]

    res = remove_text_metadata(outer_svg)
    assert res.remaining_markers == {}
    assert avif_b64 not in res.cleaned_text
    assert nested_b64 not in res.cleaned_text
    assert identify_text(res.cleaned_text).has_ai_metadata is False


# ── Forensic metadata & CLI integration ─────────────────────────────────────


def test_forensic_metadata_and_cli_on_live_a33_svgs(tmp_path: Path) -> None:
    """Forensic metadata and CLI identify/metadata work end-to-end on real A.3.3 SVGs."""
    recraft_src = CAPTURES_2026_12 / "higgsfield" / "recraft-v4-1-vector.svg"
    assert sniff_format(recraft_src.read_bytes()[:64]) == "svg"

    rec = collect_forensic_metadata(recraft_src)
    assert rec["content_format"] == "svg"
    assert rec["svg"]["c2pa_manifest_elements"] == 1
    assert "svg_c2pa_manifest" in rec["svg"]["signals"]
    assert rec["c2pa_store"]

    runner = CliRunner()
    id_res = runner.invoke(main, ["identify", str(recraft_src), "--json"])
    assert id_res.exit_code == 0, id_res.output
    payload = json.loads(id_res.output)
    assert payload["is_ai_generated"] is True
    assert payload["platform"] == "Recraft"
    assert "svg_c2pa_manifest" in payload["signals"]

    out = tmp_path / "recraft_cli_clean.svg"
    rem_res = runner.invoke(main, ["metadata", str(recraft_src), "--remove", "-o", str(out)])
    assert rem_res.exit_code == 0, rem_res.output
    assert out.exists()
    assert identify(out).is_ai_generated is None
    assert has_ai_metadata(out) is False

    # Portable metadata_record parity (no embedded raster payload bloat, identical verdict).
    from remove_ai_watermarks.identify import identify_metadata_record
    from remove_ai_watermarks.metadata_record import collect_metadata_record

    for sample in (
        recraft_src,
        CAPTURES_2026_12 / "claude-web" / "sonnet-5-6-artifact-coffee-mug.svg",
        CAPTURES_2026_12 / "higgsfield" / "nano-banana-3.svg",
    ):
        portable = json.loads(json.dumps(collect_metadata_record(sample)))
        assert portable["status"] == "complete"
        assert portable["container"] == "svg"
        assert portable["metadata_base64"] == ""
        via_record = identify_metadata_record(portable, path=sample)
        via_file = identify(sample, check_visible=False, check_invisible=False)
        assert via_record.is_ai_generated == via_file.is_ai_generated
        assert via_record.platform == via_file.platform
        assert via_record.confidence == via_file.confidence
        assert via_record.ai_source_kind == via_file.ai_source_kind
        assert sorted(s.name for s in via_record.signals) == sorted(s.name for s in via_file.signals)
        assert sorted(via_record.watermarks) == sorted(via_file.watermarks)
