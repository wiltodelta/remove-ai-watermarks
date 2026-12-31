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


def test_direct_extract_c2pa_info_fallback_on_ns0_svg(tmp_path: Path) -> None:
    """Direct extract_c2pa_info() parses C2PA A.3.3 on <ns0:svg> where c2pa-rs 0.91 fails."""
    from remove_ai_watermarks._internal.c2pa import extract_c2pa_info, read_manifest_store_json

    b64_jumbf = base64.b64encode(SYNTHETIC_JUMBF).decode("ascii")
    ns0_svg = (
        '<ns0:svg xmlns:ns0="http://www.w3.org/2000/svg" xmlns:my="http://c2pa.org/manifest" width="64" height="64">\n'
        f"  <ns0:metadata><my:manifest>{b64_jumbf}</my:manifest></ns0:metadata>\n"
        '  <ns0:rect width="64" height="64" fill="#123456"/>\n'
        "</ns0:svg>\n"
    )
    svg_path = tmp_path / "ns0_c2pa.svg"
    svg_path.write_text(ns0_svg, encoding="utf-8")

    # c2pa-rs 0.91 rejects <ns0:svg> root elements, returning None from read_manifest_store_json.
    assert read_manifest_store_json(svg_path) is None

    # Direct extract_c2pa_info() falls back to _extract_c2pa_info_svg() and recovers the manifest.
    info = extract_c2pa_info(svg_path)
    assert info.get("c2pa_manifest")
    assert "trainedAlgorithmicMedia" in str(info.get("source_type", ""))


def test_svg_remove_all_pure_vector_works_without_pixel_stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pure vector SVGs skip visible/invisible passes cleanly even without cv2/CUDA."""
    import remove_ai_watermarks.optional_deps as opt_deps
    from remove_ai_watermarks.api import remove_all

    recraft_src = CAPTURES_2026_12 / "higgsfield" / "recraft-v4-1-vector.svg"
    monkeypatch.setattr(opt_deps, "pixels_available", lambda: False)

    out = tmp_path / "recraft_all.svg"
    res = remove_all(recraft_src, out)
    assert res.output == out
    assert res.visible_label is None
    assert res.invisible == "no-signal"
    assert res.visible_status == "no_watermark"
    assert out.is_file()
    assert identify(out).is_ai_generated is None
    assert has_ai_metadata(out) is False
    assert "<path" in out.read_text(encoding="utf-8")


def _decode_embedded_layers(svg_text: str) -> list[tuple[str, bytes, Image.Image]]:
    """Decode every embedded raster data URI in ``svg_text`` into ``(subtype, raw, PIL.Image)``."""
    from remove_ai_watermarks._internal.svg import _SVG_DATA_URI_HREF_RE, _decode_base64_payload

    layers: list[tuple[str, bytes, Image.Image]] = []
    for m in _SVG_DATA_URI_HREF_RE.finditer(svg_text):
        raw = _decode_base64_payload(m.group("payload"))
        assert raw is not None
        im = Image.open(io.BytesIO(raw))
        im.load()
        layers.append((m.group("subtype").lower(), raw, im))
    return layers


def test_svg_p3_embedded_raster_pixel_cleaning_preserves_alpha_and_reuses_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """remove_all() on hybrid <ns0:svg> cleans RGBA PNG + JPEG with one engine, exact alpha, and no C2PA."""
    import numpy as np

    import remove_ai_watermarks.invisible_engine as inv_mod
    from remove_ai_watermarks.api import remove_all

    src = CAPTURES_2026_12 / "higgsfield" / "nano-banana-3.svg"
    orig_layers = _decode_embedded_layers(src.read_text(encoding="utf-8"))
    assert len(orig_layers) == 2
    assert orig_layers[0][2].mode == "RGBA"

    calls: list[tuple[str | None, tuple[int, int], str]] = []

    class _FakeEngine:
        def remove_watermark(
            self,
            *,
            image_path: Path,
            output_path: Path,
            vendor: str | None = None,
            **_kwargs: object,
        ) -> Path:
            with Image.open(image_path) as im:
                im.load()
                calls.append((vendor, im.size, im.mode))
                alpha = im.getchannel("A") if im.mode == "RGBA" else None
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
                # Deterministic pixel edit (+1 mod 256 on R channel) simulating diffusion output.
                rgb[:, :, 0] = (rgb[:, :, 0].astype(np.uint16) + 1) % 256
                out_im = Image.fromarray(rgb, mode="RGB")
                if alpha is not None:
                    out_im.putalpha(alpha)
                out_im.save(output_path)
            return output_path

    monkeypatch.setattr(inv_mod, "is_available", lambda: True)
    fake_engine = _FakeEngine()

    out = tmp_path / "nb3_all_clean.svg"
    res = remove_all(src, out, engine=fake_engine)
    assert res.invisible == "removed"
    assert len(calls) == 2
    assert all(vendor == "google" for vendor, _, _ in calls)

    # Zero surviving C2PA or AI metadata anywhere in the SVG or embedded rasters.
    assert identify(out).is_ai_generated is None
    assert has_ai_metadata(out) is False

    out_text = out.read_text(encoding="utf-8")
    # Vector & typography markup preserved verbatim.
    assert "<ns0:svg" in out_text
    assert "@font-face" in out_text

    out_layers = _decode_embedded_layers(out_text)
    assert len(out_layers) == 2

    # Layer 0 (RGBA PNG): exact dimensions, exact RGBA mode, byte-identical alpha, modified RGB pixels.
    assert out_layers[0][0] == "png"
    assert out_layers[0][2].size == orig_layers[0][2].size
    assert out_layers[0][2].mode == "RGBA"
    assert out_layers[0][2].getchannel("A").tobytes() == orig_layers[0][2].getchannel("A").tobytes()
    assert out_layers[0][2].convert("RGB").tobytes() != orig_layers[0][2].convert("RGB").tobytes()

    # Layer 1 (RGB JPEG): exact dimensions, modified pixels, zero C2PA bytes.
    assert out_layers[1][0] == "jpeg"
    assert out_layers[1][2].size == orig_layers[1][2].size
    assert out_layers[1][2].tobytes() != orig_layers[1][2].tobytes()
    assert b"jumb" not in out_layers[1][1]


def test_svg_p3_lossless_and_cpu_unavailable_and_unknown_origin_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lossless preset avoids recompression, CPU-only exits 1 on SynthID SVG, unknown origin never scrubs."""
    import remove_ai_watermarks.invisible_engine as inv_mod
    from remove_ai_watermarks.api import remove_all, remove_svg_invisible

    layered_src = CAPTURES_2026_12 / "higgsfield" / "nano-banana-3.svg"
    runner = CliRunner()

    # 1. --preset lossless-fast strips C2PA losslessly without re-encoding untouched pixels.
    out_lossless = tmp_path / "nb3_lossless.svg"
    res_lossless = runner.invoke(main, ["all", str(layered_src), "--preset", "lossless-fast", "-o", str(out_lossless)])
    assert res_lossless.exit_code == 0, res_lossless.output
    assert out_lossless.is_file()
    assert has_ai_metadata(out_lossless) is False
    orig_imgs = [im.tobytes() for _, _, im in _decode_embedded_layers(layered_src.read_text("utf-8"))]
    clean_imgs = [im.tobytes() for _, _, im in _decode_embedded_layers(out_lossless.read_text("utf-8"))]
    assert clean_imgs == orig_imgs

    # 2. CPU-only (invisible_engine unavailable): CLI `all` writes metadata-stripped SVG, warns, exits 1.
    monkeypatch.setattr(inv_mod, "is_available", lambda: False)
    out_cpu = tmp_path / "nb3_cpu.svg"
    res_cpu = runner.invoke(main, ["all", str(layered_src), "-o", str(out_cpu)])
    assert res_cpu.exit_code == 1
    assert "WARNING: the invisible (SynthID) watermark was NOT removed" in res_cpu.output
    assert out_cpu.is_file()
    assert has_ai_metadata(out_cpu) is False

    # 3. Unknown-origin embedded raster: never scrubs invisible pixels without --force / --vendor.
    clean_png_buf = io.BytesIO()
    Image.new("RGBA", (32, 32), (80, 120, 160, 200)).save(clean_png_buf, format="PNG")
    b64_clean = base64.b64encode(clean_png_buf.getvalue()).decode("ascii")
    unknown_svg = tmp_path / "unknown_origin.svg"
    unknown_svg.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg"><image href="data:image/png;base64,{b64_clean}"/></svg>\n',
        encoding="utf-8",
    )

    class _NeverCallEngine:
        def remove_watermark(self, **_kwargs: object) -> Path:
            raise AssertionError("Engine must not run on unknown-origin SVG")

    monkeypatch.setattr(inv_mod, "is_available", lambda: True)
    out_unk = tmp_path / "unknown_all.svg"
    unk_res = remove_all(unknown_svg, out_unk, engine=_NeverCallEngine())
    assert unk_res.invisible == "no-signal"

    inv_path, inv_outcome = remove_svg_invisible(unknown_svg, tmp_path / "unknown_inv.svg", engine=_NeverCallEngine())
    assert inv_path is None
    assert inv_outcome == "no-signal"
    assert not (tmp_path / "unknown_inv.svg").exists()

    cli_inv = runner.invoke(main, ["invisible", str(unknown_svg), "-o", str(tmp_path / "cli_unk_inv.svg")])
    assert cli_inv.exit_code == 2
    assert not (tmp_path / "cli_unk_inv.svg").exists()


def test_svg_p3_visible_cli_and_animated_gif_preservation(tmp_path: Path) -> None:
    """CLI `visible` cleans embedded RGBA PNG when forced, exits 2 when absent, and preserves animated GIFs."""
    from remove_ai_watermarks._internal.svg import _SVG_DATA_URI_HREF_RE, _decode_base64_payload
    from remove_ai_watermarks.api import remove_all

    runner = CliRunner()

    # 1. Pure vector SVG -> `visible` exits 2 (EXIT_NO_VISIBLE_MARK) and writes nothing.
    recraft_src = CAPTURES_2026_12 / "higgsfield" / "recraft-v4-1-vector.svg"
    out_vec = tmp_path / "vec_vis.svg"
    res_vec = runner.invoke(main, ["visible", str(recraft_src), "-o", str(out_vec)])
    assert res_vec.exit_code == 2
    assert not out_vec.exists()

    # 2. Hybrid RGBA PNG SVG with C2PA -> `visible --mark gemini --no-detect` fills region, keeps alpha, strips C2PA.
    rgba = Image.new("RGBA", (128, 128), (40, 80, 120, 255))
    # Leave top-left corner transparent to prove alpha preservation.
    for x in range(16):
        for y in range(16):
            rgba.putpixel((x, y), (0, 0, 0, 0))
    orig_alpha = rgba.getchannel("A").tobytes()
    png_buf = io.BytesIO()
    info = PngInfo()
    info.add_text("parameters", "a cute icon\nSteps: 20, Sampler: Euler, Model: flux")
    rgba.save(png_buf, format="PNG", pnginfo=info)
    b64_png = base64.b64encode(png_buf.getvalue()).decode("ascii")
    vis_svg = tmp_path / "rgba_vis.svg"
    vis_svg.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128">\n'
        f'  <image href="data:image/png;base64,{b64_png}" width="128" height="128"/>\n'
        f'  <text x="8" y="24">Keep me</text>\n'
        f"</svg>\n",
        encoding="utf-8",
    )
    out_vis = tmp_path / "rgba_vis_clean.svg"
    res_vis = runner.invoke(
        main,
        ["visible", str(vis_svg), "--mark", "gemini", "--no-detect", "--backend", "cv2", "-o", str(out_vis)],
    )
    assert res_vis.exit_code == 0, res_vis.output
    assert out_vis.is_file()
    assert has_ai_metadata(out_vis) is False
    out_vis_text = out_vis.read_text("utf-8")
    assert '<text x="8" y="24">Keep me</text>' in out_vis_text
    m = _SVG_DATA_URI_HREF_RE.search(out_vis_text)
    assert m is not None
    out_im = Image.open(io.BytesIO(_decode_base64_payload(m.group("payload")) or b""))
    assert out_im.mode == "RGBA"
    assert out_im.size == (128, 128)
    assert out_im.getchannel("A").tobytes() == orig_alpha

    # 3. Animated GIF embedded in SVG keeps all frames under remove_all(..., include_invisible=False).
    gif_buf = io.BytesIO()
    f0 = Image.new("RGB", (24, 24), (200, 40, 40))
    f1 = Image.new("RGB", (24, 24), (40, 40, 200))
    f0.save(gif_buf, format="GIF", save_all=True, append_images=[f1], comment=b"Generated by Midjourney")
    b64_gif = base64.b64encode(gif_buf.getvalue()).decode("ascii")
    gif_svg = tmp_path / "anim.svg"
    gif_svg.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg"><image href="data:image/gif;base64,{b64_gif}"/></svg>\n',
        encoding="utf-8",
    )
    out_gif_svg = tmp_path / "anim_clean.svg"
    remove_all(gif_svg, out_gif_svg, include_invisible=False)
    assert has_ai_metadata(out_gif_svg) is False
    gm = _SVG_DATA_URI_HREF_RE.search(out_gif_svg.read_text("utf-8"))
    assert gm is not None
    out_gif = Image.open(io.BytesIO(_decode_base64_payload(gm.group("payload")) or b""))
    assert getattr(out_gif, "n_frames", 1) == 2


def test_svg_batch_routes_through_svg_pipeline_across_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`batch` processes `.svg` via the SVG/image pipeline in every mode and never runs LLM text rewriting on SVG."""
    import remove_ai_watermarks as raiw
    import remove_ai_watermarks.invisible_engine as inv_mod
    import remove_ai_watermarks.text as text_mod

    src_dir = tmp_path / "in"
    src_dir.mkdir()
    rgba = Image.new("RGBA", (64, 64), (40, 80, 120, 255))
    png_buf = io.BytesIO()
    info = PngInfo()
    info.add_text("parameters", "prompt\nSteps: 20, Sampler: Euler, Model: flux")
    rgba.save(png_buf, format="PNG", pnginfo=info)
    b64_png = base64.b64encode(png_buf.getvalue()).decode("ascii")
    svg_file = src_dir / "art.svg"
    svg_file.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg"><image href="data:image/png;base64,{b64_png}"/></svg>\n',
        encoding="utf-8",
    )

    runner = CliRunner()

    # 1. `batch --mode visible` includes `.svg` (does not exit 2 or skip it) and strips AI metadata.
    out_vis = tmp_path / "out_vis"
    res_vis = runner.invoke(main, ["batch", str(src_dir), "--mode", "visible", "--backend", "cv2", "-o", str(out_vis)])
    assert res_vis.exit_code == 0, res_vis.output
    assert (out_vis / "art.svg").is_file()
    assert has_ai_metadata(out_vis / "art.svg") is False

    # 2. `batch --mode all --force` must NOT route `.svg` into `remove_text_all` (LLM text rewriter).
    real_remove_text_all = text_mod.remove_text_all

    def _forbid_svg_text_all(source: Path, *args: object, **kwargs: object) -> object:
        if Path(source).suffix.lower() == ".svg":
            raise AssertionError("batch must not route .svg to remove_text_all")
        return real_remove_text_all(source, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(text_mod, "remove_text_all", _forbid_svg_text_all)
    monkeypatch.setattr(inv_mod, "is_available", lambda: True)

    called_layers: list[Path] = []

    class _StubEngine:
        def remove_watermark(self, *, image_path: Path, output_path: Path, **_kwargs: object) -> Path:
            called_layers.append(Path(image_path))
            Image.new("RGB", (64, 64), (10, 20, 30)).save(output_path, format="PNG")
            return Path(output_path)

    out_inv = tmp_path / "out_inv"
    summary = raiw.remove_batch(src_dir, out_inv, mode="invisible", force=True, engine=_StubEngine())
    assert summary.processed == 1
    assert summary.failed == 0
    assert len(called_layers) == 1
    assert (out_inv / "art.svg").is_file()
    assert has_ai_metadata(out_inv / "art.svg") is False

    # 3. CLI `batch --mode all --preset lossless-fast` also skips remove_text_all for `.svg`.
    out_all = tmp_path / "out_all"
    res_all = runner.invoke(
        main, ["batch", str(src_dir), "--mode", "all", "--preset", "lossless-fast", "-o", str(out_all)]
    )
    assert res_all.exit_code == 0, res_all.output
    assert (out_all / "art.svg").is_file()
    assert has_ai_metadata(out_all / "art.svg") is False

    # Top-level lazy exports exist and resolve cleanly.
    assert raiw.SvgVisibleResult is not None
    assert callable(raiw.remove_svg_visible)
    assert callable(raiw.remove_svg_invisible)


def test_svg_remove_all_transposes_exif_rotated_rgba_alpha_and_keeps_icc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`_remove_all_svg` EXIF-transposes reattached alpha and keeps the source ICC profile."""
    from PIL import ImageCms, ImageOps

    import remove_ai_watermarks.invisible_engine as inv_mod
    from remove_ai_watermarks._internal.svg import _SVG_DATA_URI_HREF_RE, _decode_base64_payload
    from remove_ai_watermarks.api import remove_all

    # Build a non-square 48x32 RGBA PNG with EXIF Orientation=6 (90 deg CW -> 32x48 upright) and sRGB ICC profile.
    src_rgba = Image.new("RGBA", (48, 32), (40, 80, 120, 255))
    for x in range(10):
        for y in range(6):
            src_rgba.putpixel((x, y), (40, 80, 120, 0))
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 CW
    srgb_icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    png_buf = io.BytesIO()
    src_rgba.save(png_buf, format="PNG", exif=exif.tobytes(), icc_profile=srgb_icc)
    b64_png = base64.b64encode(png_buf.getvalue()).decode("ascii")

    svg_path = tmp_path / "rotated_rgba.svg"
    svg_path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg"><image href="data:image/png;base64,{b64_png}"/></svg>\n',
        encoding="utf-8",
    )

    class _ExifTransposingRgbEngine:
        """Simulates a diffusion engine that applies EXIF transpose and outputs opaque RGB without ICC."""

        def remove_watermark(self, *, image_path: Path, output_path: Path, **_kwargs: object) -> Path:
            with Image.open(image_path) as im:
                transposed = ImageOps.exif_transpose(im).convert("RGB")
                transposed.save(output_path, format="PNG")
            return Path(output_path)

    monkeypatch.setattr(inv_mod, "is_available", lambda: True)
    out_svg = tmp_path / "rotated_rgba_clean.svg"
    res = remove_all(svg_path, out_svg, force=True, engine=_ExifTransposingRgbEngine())
    assert res.invisible == "removed"
    assert out_svg.is_file()

    m = _SVG_DATA_URI_HREF_RE.search(out_svg.read_text("utf-8"))
    assert m is not None
    out_im = Image.open(io.BytesIO(_decode_base64_payload(m.group("payload")) or b""))
    assert out_im.mode == "RGBA"
    assert out_im.size == (32, 48)
    expected_alpha = ImageOps.exif_transpose(Image.open(io.BytesIO(png_buf.getvalue()))).getchannel("A").tobytes()
    assert out_im.getchannel("A").tobytes() == expected_alpha
    assert out_im.info.get("icc_profile") == srgb_icc
