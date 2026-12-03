"""Regressions: no data loss on failed writes, no privacy leaks, no invented AI claims."""

from __future__ import annotations

import hashlib
import io
import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from remove_ai_watermarks import image_io, integration, metadata, trustmark_detector
from remove_ai_watermarks._internal.c2pa import markers_claim_ai
from remove_ai_watermarks._internal.constants import VIDEO_PROFILE_ALIASES
from remove_ai_watermarks._internal.tiff_strip import strip_tiff_metadata_lossless
from remove_ai_watermarks.identify import _integrity_clashes, _vendor_of
from remove_ai_watermarks.metadata import get_ai_metadata, remove_ai_metadata, strip_and_verify


def _operation(name: str) -> dict:
    return next(item for item in integration.operation_catalog() if item["id"] == name)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ── AI claims ──


@pytest.mark.parametrize(
    "markers",
    [
        {"has_c2pa": "True", "type": "C2PA", "c2pa_manifest": "store"},
        {"c2pa_validation_codes": "[]", "c2pa_failed_codes": "[]", "soft_binding_vendors": "['Adobe TrustMark']"},
        {"app_provenance": "App export provenance (ByteDance Doubao)"},
        {"some_future_key": "x"},
        {"Software": "Adobe Photoshop"},
        {"c2pa_integrity": "invalid", "source_type": "trainedAlgorithmicMedia"},
        {"c2pa_signature": "invalid", "synthid_watermark": "present according to Google provenance"},
    ],
)
def test_neutral_or_invalid_markers_do_not_claim_ai(markers):
    assert markers_claim_ai(markers) is False


@pytest.mark.parametrize(
    "key",
    [
        "audio_generator",
        "aigc_label",
        "app_aigc",
        "kling_sei",
        "ai_sei",
        "ai_obu",
        "xai_signature",
        "ai_system",
        "huggingface_job",
        "samsung_genai",
        "exif_generator",
        "synthid_watermark",
        "parameters",
        "prompt",
        "workflow",
        "sd-metadata",
        "dream",
        "videoai",
        "topazcloud",
        "description",
        "com.apple.quicktime.description",
    ],
)
def test_explicit_ai_markers_still_claim_ai(key):
    assert markers_claim_ai({key: "x"}) is True


def test_valid_app_claim_survives_an_invalid_credential():
    assert markers_claim_ai({"c2pa_integrity": "invalid", "aigc_label": "China AIGC label (TC260)"}) is True


def test_matroska_manifest_reports_only_the_shared_c2pa_fields(tmp_path, monkeypatch):
    from remove_ai_watermarks._internal import ebml

    source = tmp_path / "neutral.mkv"
    source.write_bytes(ebml.EBML_MAGIC + b"\x00" * 64)
    monkeypatch.setattr(ebml, "c2pa_attachment_payloads", lambda _path: [b"c2pa neutral manifest"])
    markers = get_ai_metadata(source)
    assert "c2pa_manifest" in markers
    assert not {"has_c2pa", "type", "c2pa_validation_codes"} & markers.keys()
    assert markers_claim_ai(markers) is False


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        (["is_ai_lyric"], "App AIGC disclosure (ByteDance CapCut AI) audio/text tools only"),
        (["is_use_voice_clone"], "App AIGC disclosure (ByteDance CapCut AI) audio/text tools only"),
        (["is_use_aimusic_bgm"], "App AIGC disclosure (ByteDance CapCut AI) audio/text tools only"),
        (["is_use_aimusic_vocal"], "App AIGC disclosure (ByteDance CapCut AI) audio/text tools only"),
        (["is_use_jichuang_mode_in_ai_writer"], "App AIGC disclosure (ByteDance CapCut AI) audio/text tools only"),
        (["is_use_ai_video_generation"], "App AIGC disclosure (ByteDance CapCut AI)"),
        (["is_use_ai_image_generation"], "App AIGC disclosure (ByteDance CapCut AI)"),
        (["is_aimusic_mv"], "App AIGC disclosure (ByteDance CapCut AI)"),
        (["is_use_voice_clone", "is_use_ai_video_generation"], "App AIGC disclosure (ByteDance CapCut AI)"),
    ],
)
def test_capcut_audio_and_text_flags_are_reported_apart_from_visual_ones(tmp_path, flags, expected):
    payload = json.dumps({"data": {"product": "vicut", **dict.fromkeys(flags, 1)}})
    exif = Image.Exif()
    exif[270] = payload
    path = tmp_path / "capcut.jpg"
    Image.new("RGB", (16, 16)).save(path, exif=exif)
    assert get_ai_metadata(path)["app_aigc"] == expected
    _, leftover = strip_and_verify(path)
    assert leftover == {}
    assert get_ai_metadata(path) == {}


@pytest.mark.parametrize(
    ("text", "vendor"),
    [
        ("Runway", "Runway"),
        ("Suno", "Suno"),
        ("Suno Inc", "Suno"),
        ("Udio", "Udio"),
        ("Pixlr Studio", None),
        ("My Audio Tool", None),
        ("Tsunoda", None),
        ("CapCut (C2PA signer)", None),
        ("Jianying", None),
        ("Higgsfield AI", None),
        ("MindVideo", None),
    ],
)
def test_vendor_names_cover_generators_but_not_editors(text, vendor):
    assert _vendor_of(text) == vendor


def test_new_generator_vendor_takes_part_in_the_clash_check():
    claims = {"c2pa": _vendor_of("Runway"), "exif_generator": _vendor_of("Ideogram")}
    assert _integrity_clashes(claims, None, camera_has_ai_marker=True)


# ── TIFF ──


def _tiff(path: Path) -> bytes:
    """Build a one-pixel TIFF with GPS, EXIF and Interop IFDs and identifying tags."""
    blob = bytearray(b"II*\x00" + struct.pack("<I", 8) + b"\x00" * 1200)
    cursor = 600

    def put(raw: bytes) -> int:
        nonlocal cursor
        at = cursor
        blob[at : at + len(raw)] = raw
        cursor += len(raw) + len(raw) % 2
        return at

    def ifd(at: int, entries: list[tuple[int, int, int, int]]) -> None:
        raw = struct.pack("<H", len(entries))
        raw += b"".join(struct.pack("<HHII", *entry) for entry in entries) + struct.pack("<I", 0)
        blob[at : at + len(raw)] = raw

    def text(tag: int, value: bytes) -> tuple[int, int, int, int]:
        return (tag, 2, len(value), put(value))

    ifd(300, [text(1, b"GPS-SECRET\x00")])
    ifd(340, [text(1, b"INTEROP-SECRET\x00")])
    ifd(380, [text(42033, b"EXIF-SERIAL\x00"), (40965, 4, 1, 340)])
    ifd(
        8,
        [
            (256, 3, 1, 1),
            (257, 3, 1, 1),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            text(272, b"SECRET-MODEL\x00"),
            (273, 4, 1, put(b"\xab\x00")),
            (279, 4, 1, 1),
            text(306, b"2026:01:02 03:04:05\x00"),
            text(316, b"SECRET-HOST\x00"),
            (34665, 4, 1, 380),
            (34853, 4, 1, 300),
            text(50708, b"Camera Profile\x00"),
            text(50735, b"SECRET-SERIAL\x00"),
        ],
    )
    path.write_bytes(blob)
    return bytes(blob)


_TIFF_SECRETS = (b"GPS-SECRET", b"INTEROP-SECRET", b"EXIF-SERIAL", b"SECRET-MODEL", b"2026:01:02", b"SECRET-HOST")


def test_tiff_remove_all_drops_location_and_device_identity(tmp_path):
    source, out = tmp_path / "in.tif", tmp_path / "out.tif"
    _tiff(source)
    assert strip_tiff_metadata_lossless(source, out, keep_standard=False)
    data = out.read_bytes()
    for secret in (*_TIFF_SECRETS, b"SECRET-SERIAL"):
        assert secret not in data
    assert b"Camera Profile" in data
    with Image.open(out) as image:
        assert 34853 not in image.tag_v2
        assert image.getpixel((0, 0)) == 0xAB


def test_tiff_default_strip_keeps_standard_tags(tmp_path):
    source, out = tmp_path / "in.tif", tmp_path / "out.tif"
    before = _tiff(source)
    assert strip_tiff_metadata_lossless(source, out, keep_standard=True)
    assert out.read_bytes() == before


# ── Writes ──


@pytest.mark.parametrize("mode", ["visible", "all", "invisible"])
def test_failed_image_write_keeps_the_existing_file(tmp_path, monkeypatch, mode):
    from remove_ai_watermarks import api

    source = tmp_path / "in" / "a.png"
    source.parent.mkdir()
    Image.new("RGB", (64, 64), (10, 20, 30)).save(source)
    out_dir = source.parent if mode == "visible" else tmp_path / "out"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / "a.png"
    if out != source:
        out.write_bytes(b"earlier result")
    before = _sha(out)
    real_imwrite = image_io.imwrite

    def torn(path, *args, **kwargs):
        if Path(path).parent.resolve() != out_dir.resolve():
            return real_imwrite(path, *args, **kwargs)
        Path(path).write_bytes(b"half")
        return False

    monkeypatch.setattr(image_io, "imwrite", torn)
    summary = api.remove_batch(source.parent, out_dir, mode=mode, include_invisible=False)
    assert summary.failed == 1
    assert "failed to" in summary.errors[0][1]
    assert _sha(out) == before
    assert [p.name for p in out_dir.iterdir()] == ["a.png"]


def test_16_bit_alpha_is_scaled_to_8_bit_colour(tmp_path):
    out = tmp_path / "out.png"
    bgr = np.full((4, 4, 3), 200, np.uint8)
    alpha = np.full((4, 4), 65535, np.uint16)
    alpha[0, 0] = 32896
    assert image_io.write_bgr_with_alpha(out, bgr, alpha)
    got_bgr, got_alpha = image_io.read_bgr_and_alpha(out)
    assert got_bgr.dtype == np.uint8
    assert (got_bgr == 200).all()
    assert got_alpha[0, 0] == 128
    assert got_alpha[1, 1] == 255


def test_8_bit_alpha_is_scaled_to_16_bit_colour(tmp_path):
    out = tmp_path / "out.png"
    assert image_io.write_bgr_with_alpha(out, np.full((4, 4, 3), 50000, np.uint16), np.full((4, 4), 255, np.uint8))
    got_bgr, got_alpha = image_io.read_bgr_and_alpha(out)
    assert (got_bgr == 50000).all()
    assert (got_alpha == 65535).all()


@pytest.mark.parametrize("in_place", [True, False])
def test_surviving_marker_leaves_the_destination_untouched(tmp_path, monkeypatch, in_place):
    source = tmp_path / "a.jpg"
    Image.effect_noise((64, 64), 80).convert("RGB").save(source, quality=80)
    out = source if in_place else tmp_path / "out.jpg"
    if not in_place:
        out.write_bytes(b"earlier result")
    before = _sha(out)
    monkeypatch.setattr(metadata, "get_ai_metadata", lambda _path: {"c2pa_manifest": "stuck"})
    written, leftover = strip_and_verify(source, None if in_place else out)
    assert written == out
    assert leftover == {"c2pa_manifest": "stuck"}
    assert _sha(out) == before
    assert len(list(tmp_path.iterdir())) == (1 if in_place else 2)


def test_in_place_strip_keeps_permissions_and_symlink(tmp_path):
    real, link = tmp_path / "real.png", tmp_path / "link.png"
    Image.new("RGB", (8, 8)).save(real)
    real.chmod(0o600)
    original_permissions = real.stat().st_mode & 0o777
    link.symlink_to(real)
    strip_and_verify(link)
    assert link.is_symlink()
    assert real.stat().st_mode & 0o777 == original_permissions


# ── Animations ──


def _frames() -> list[Image.Image]:
    return [Image.new("RGB", (32, 32), color) for color in ("red", "green", "blue")]


def _animated(path: Path) -> list[bytes]:
    first, *rest = _frames()
    exif = Image.Exif()
    exif[274] = 6
    extra = {"lossless": True} if path.suffix == ".webp" else {}
    xmp = b"<x:xmpmeta xmlns:x='adobe:ns:meta/'><Iptc4xmpExt:AISystemUsed>Gen</Iptc4xmpExt:AISystemUsed></x:xmpmeta>"
    if path.suffix == ".webp":
        extra["xmp"] = xmp
    else:
        from PIL.PngImagePlugin import PngInfo

        info = PngInfo()
        info.add_text("parameters", "a prompt")
        extra["pnginfo"] = info
    first.save(path, save_all=True, append_images=rest, duration=100, exif=exif, **extra)
    return _pixels(path)


def _pixels(path: Path) -> list[bytes]:
    with Image.open(path) as image:
        frames = []
        for index in range(image.n_frames):
            image.seek(index)
            frames.append(image.convert("RGB").tobytes())
        return frames


@pytest.mark.parametrize("keep_standard", [True, False])
@pytest.mark.parametrize("suffix", [".png", ".webp"])
def test_animation_keeps_every_frame(tmp_path, suffix, keep_standard):
    path = tmp_path / f"a{suffix}"
    frames = _animated(path)
    assert len(frames) == 3
    assert get_ai_metadata(path)
    _, leftover = strip_and_verify(path, keep_standard=keep_standard)
    assert leftover == {}
    assert _pixels(path) == frames
    with Image.open(path) as image:
        assert image.getexif().get(274) == (6 if keep_standard else None)
        assert "xmp" not in image.info


def test_webp_frame_private_chunks_are_dropped(tmp_path):
    path, out = tmp_path / "a.webp", tmp_path / "out.webp"
    _animated(path)
    data = path.read_bytes()
    at = data.index(b"ANMF")
    (size,) = struct.unpack_from("<I", data, at + 4)
    secret = b"PRIV" + struct.pack("<I", 6) + b"secret"
    data = (
        data[: at + 4]
        + struct.pack("<I", size + len(secret))
        + data[at + 8 : at + 8 + size]
        + secret
        + data[at + 8 + size :]
    )
    path.write_bytes(b"RIFF" + struct.pack("<I", len(data) - 8) + data[8:])
    remove_ai_metadata(path, out)
    assert b"secret" not in out.read_bytes()
    assert len(_pixels(out)) == 3


def test_animation_is_never_flattened_into_another_format(tmp_path):
    path, out = tmp_path / "a.png", tmp_path / "out.jpg"
    _animated(path)
    with pytest.raises(ValueError, match="animation frames"):
        strip_and_verify(path, out)
    assert not out.exists()


def test_recovery_pass_does_not_flatten_an_animation(tmp_path, monkeypatch):
    path = tmp_path / "a.png"
    _animated(path)
    before = _sha(path)
    calls = []

    def scan(_path):
        calls.append(1)
        return {"c2pa_manifest": "stuck"} if len(calls) == 1 else {}

    monkeypatch.setattr(metadata, "get_ai_metadata", scan)
    _, leftover = strip_and_verify(path)
    assert leftover
    assert _sha(path) == before


# ── Integration guards ──


def test_hard_linked_output_is_refused_and_the_source_is_unchanged(tmp_path):
    source, out = tmp_path / "a.jpg", tmp_path / "b.jpg"
    Image.new("RGB", (8, 8)).save(source)
    os.link(source, out)
    before = _sha(source)
    with pytest.raises(ValueError, match="differ from the source"):
        integration.run_operation(
            _operation("cli_metadata"), {"source": str(source), "output": str(out), "remove": True}
        )
    assert _sha(source) == before


def test_batch_output_holding_a_hard_link_to_a_source_is_refused(tmp_path):
    from remove_ai_watermarks import mcp_server

    source, out = tmp_path / "in", tmp_path / "out"
    source.mkdir()
    out.mkdir()
    (source / "a.png").write_bytes(b"x")
    os.link(source / "a.png", out / "a.png")
    with pytest.raises(ValueError, match="differ from the source"):
        integration.plan_operation(_operation("cli_batch"), {"directory": str(source), "output_dir": str(out)})
    with pytest.raises(mcp_server.ToolInputError, match="must differ"):
        mcp_server._batch_command(
            {"directory": str(source), "output_dir": str(out), "media": "image", "mode": "metadata"}
        )


@pytest.mark.parametrize(("alias", "canonical"), VIDEO_PROFILE_ALIASES.items())
def test_old_video_profile_names_reach_the_cli_as_current_ones(alias, canonical):
    operation = _operation("cli_video_invisible")
    values = integration.validate_arguments(operation, {"source": "a.mp4", "profile": alias})
    assert values["profile"] == canonical
    spec = next(p["schema"] for p in operation["parameters"] if p["name"] == "profile")
    assert alias not in spec["enum"]


def test_unknown_profile_is_still_rejected():
    with pytest.raises(ValueError, match="must be one of"):
        integration.validate_arguments(_operation("cli_video_invisible"), {"source": "a.mp4", "profile": "nope"})


# ── TrustMark ──


def test_failed_trustmark_verification_publishes_nothing(tmp_path, monkeypatch):
    class Decoder:
        calls = 0

        def decode(self, _image, mode="binary"):
            self.calls += 1
            if self.calls > 2:
                raise MemoryError("decoder died")
            return "1" * 61, True, 1

        def remove_watermark(self, image):
            return image.copy()

    decoder = Decoder()
    monkeypatch.setattr(trustmark_detector, "is_available", lambda: True)
    monkeypatch.setattr(trustmark_detector, "_decoder_for_variant", lambda _variant: decoder)
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64)).save(buffer, "PNG")
    source, out = tmp_path / "a.png", tmp_path / "out.png"
    source.write_bytes(buffer.getvalue())
    with pytest.raises(RuntimeError, match="could not verify"):
        trustmark_detector.remove_trustmark(source, out)
    assert [p.name for p in tmp_path.iterdir()] == ["a.png"]
    # The public detector stays best-effort.
    assert trustmark_detector.detect_trustmark(source) is None
