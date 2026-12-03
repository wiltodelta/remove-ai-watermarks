#!/usr/bin/env python3
"""Prepare, run, record, and verify development-only provider oracle checks.

The provider services are not interchangeable. This tool gives their manual and
programmatic workflows one local, hash-bound record format without treating one
provider's negative result as evidence about another provider's watermark.

It never submits a remote request unless ``check-openai``, ``check-microsoft``,
or ``run-web`` is invoked with the explicit upload acknowledgement. Manual batches are written
outside the repository and remain unsubmitted until a maintainer uses the named
provider surface and records its verbatim response.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import sys
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict, cast

import click
from PIL import Image

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SLOTS_PATH = REPOSITORY_ROOT / ".oracle-slots.json"
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

log = logging.getLogger(__name__)

FORMAT_VERSION = 2
WATERMARK_RESULTS = {"detected", "not_detected", "indeterminate", "refused", "unreachable"}
PROVENANCE_RESULTS = {"present", "absent", "indeterminate", "unavailable"}

_IMAGE_SUFFIXES = {".jpeg", ".jpg", ".png", ".webp"}
_VIDEO_SUFFIXES = {".mp4"}
_AUDIO_SUFFIXES = {".mp3", ".wav"}


@dataclass(frozen=True)
class OracleSurface:
    """Stable routing information for one provider-oracle surface."""

    key: str
    provider_key: str
    provider: str
    signal_family: str
    surface: str
    automation: Literal["api", "manual", "playwright", "real_browser"]
    url: str
    media_types: tuple[str, ...]
    project_evidence: tuple[str, ...]
    prompt: str | None
    clean_result_note: str
    account_slots: bool
    network_slots: bool

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-safe catalog row."""
        return asdict(self)


class Preparation(TypedDict):
    """Integrity facts created while preparing one upload."""

    metadata_stripped: bool
    pixels_preserved: bool | None
    bytes_preserved: bool
    pixel_sha256: str | None
    width: int | None
    height: int | None
    format: str
    hygiene_verified: NotRequired[bool]
    stream_hashes: NotRequired[dict[str, str]]


class BatchRow(Preparation):
    """One immutable media identity in a prepared batch."""

    artifact_id: str
    index: int
    source_path: str
    source_sha256: str
    upload_path: str
    upload_sha256: str
    media_type: str


class ResultRow(TypedDict):
    """One mutable external-oracle response bound to an immutable upload."""

    artifact_id: str
    upload_sha256: str
    watermark_result: str | None
    provenance_result: str | None
    raw_response: str | None
    checked_at: str | None


class ExecutionSlot(TypedDict):
    """A non-secret account, browser, and network routing label."""

    name: str
    surface: str
    account_label: str | None
    browser_profile: str | None
    google_account_index: NotRequired[int | None]
    network_label: str
    proxy_url_env: NotRequired[str | None]
    api_key_env: NotRequired[str | None]


class ManifestDocument(TypedDict):
    """Validated top-level immutable manifest fields used by this tool."""

    format_version: int
    status: str
    created_at: str
    provider: str
    surface: str
    oracle: dict[str, object]
    slot: ExecutionSlot | None
    row_count: int
    rows: list[BatchRow]


class ResultsDocument(TypedDict):
    """Validated top-level mutable result fields used by this tool."""

    format_version: int
    manifest_sha256: str
    provider: str
    surface: str
    rows: list[ResultRow]


SURFACES: dict[str, OracleSurface] = {
    "bedrock-api": OracleSurface(
        key="bedrock-api",
        provider_key="amazon",
        provider="Amazon Bedrock",
        signal_family="nova_watermark",
        surface="Amazon Bedrock DetectGeneratedContent API",
        automation="api",
        url="https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_DetectGeneratedContent.html",
        media_types=("image",),
        project_evidence=("image",),
        prompt=None,
        clean_result_note=(
            'Record detected for {"detectionResult": "GENERATED"} and not_detected for '
            '{"detectionResult": "NOT_GENERATED"} under IAM bedrock:DetectGeneratedContent; '
            "Nova Sonic audio verification is requested through an AWS account team."
        ),
        account_slots=True,
        network_slots=True,
    ),
    "capcut-web": OracleSurface(
        key="capcut-web",
        provider_key="bytedance",
        provider="ByteDance",
        signal_family="capcut_watermark",
        surface="CapCut AI Content Detector",
        automation="playwright",
        url="https://ai-generated-detect.capcut.com/",
        media_types=("image", "video", "audio"),
        project_evidence=("video", "audio"),
        prompt=None,
        clean_result_note=(
            "Record watermark detection separately from C2PA/metadata hits; verify returned receipt bindings "
            "offline when available."
        ),
        account_slots=False,
        network_slots=True,
    ),
    "cartesia-api": OracleSurface(
        key="cartesia-api",
        provider_key="cartesia",
        provider="Cartesia",
        signal_family="sonic_watermark",
        surface="Cartesia Watermark Detection API",
        automation="api",
        url="https://docs.cartesia.ai/api-reference/watermark/detect",
        media_types=("audio", "video"),
        project_evidence=(),
        prompt=None,
        clean_result_note=(
            'Record detected for {"detected": true} and not_detected for {"detected": false}; '
            "the API checks Cartesia Sonic audio watermarks independent of C2PA."
        ),
        account_slots=True,
        network_slots=True,
    ),
    "cartesia-web": OracleSurface(
        key="cartesia-web",
        provider_key="cartesia",
        provider="Cartesia",
        signal_family="sonic_watermark",
        surface="Cartesia Watermark Detector",
        automation="playwright",
        url="https://www.cartesia.ai/watermark-detector",
        media_types=("audio", "video"),
        project_evidence=(),
        prompt=None,
        clean_result_note=(
            "Record the settled Cartesia Sonic watermark verdict under --acknowledge-uploads; stop immediately "
            "as refused when Cloudflare Turnstile gates the form, and prefer cartesia-api."
        ),
        account_slots=False,
        network_slots=True,
    ),
    "elevenlabs-api": OracleSurface(
        key="elevenlabs-api",
        provider_key="elevenlabs",
        provider="ElevenLabs",
        signal_family="elevenlabs_watermark",
        surface="ElevenLabs Content Provenance API",
        automation="api",
        url="https://elevenlabs.io/docs/api-reference/content-provenance/verify-watermark",
        media_types=("audio",),
        project_evidence=("audio",),
        prompt=None,
        clean_result_note=(
            'Record detected for {"is_detected": true} and not_detected for {"is_detected": false}; '
            "the endpoint checks the ElevenLabs waveform watermark independent of C2PA."
        ),
        account_slots=True,
        network_slots=True,
    ),
    "elevenlabs-web": OracleSurface(
        key="elevenlabs-web",
        provider_key="elevenlabs",
        provider="ElevenLabs",
        signal_family="elevenlabs_watermark",
        surface="ElevenLabs Audio Detector",
        automation="playwright",
        url="https://elevenlabs.io/docs/eleven-creative/audio-tools/audio-detector",
        media_types=("audio",),
        project_evidence=(),
        prompt=None,
        clean_result_note=(
            "Preserve mechanism-specific evidence: the UI runs ElevenLabs watermark detection first, "
            "then falls back to an AI speech classifier; do not record classifier probability as a watermark hit."
        ),
        account_slots=False,
        network_slots=True,
    ),
    "gemini-web": OracleSurface(
        key="gemini-web",
        provider_key="google",
        provider="Google",
        signal_family="synthid",
        surface="Gemini app verification",
        automation="real_browser",
        url="https://gemini.google.com/",
        media_types=("image", "video", "audio"),
        project_evidence=("image", "video", "audio"),
        prompt=(
            "Does this image/video/audio contain a SynthID watermark? Use the SynthID verification tool only; "
            "do not infer from visible content, logos, text, or metadata."
        ),
        clean_result_note="Use not_detected only for an explicit SynthID-negative result; preserve unclear results.",
        account_slots=True,
        network_slots=True,
    ),
    "synthid-web": OracleSurface(
        key="synthid-web",
        provider_key="google",
        provider="Google",
        signal_family="synthid",
        surface="SynthID Detector",
        automation="playwright",
        url="https://synthid.com/",
        media_types=("image", "video", "audio"),
        project_evidence=(),
        prompt=None,
        clean_result_note=(
            "Record detected only for the explicit label Watermark detected, and not_detected for "
            "Watermark not detected or SynthID was not detected. The portal reports partner SynthID from "
            "Google DeepMind, Nvidia, OpenAI, and Kakao without naming which partner. A not_detected "
            "result is not proof of human authorship. Preserve quota, sign-in, and unclear wording."
        ),
        account_slots=False,
        network_slots=True,
    ),
    "inworld-web": OracleSurface(
        key="inworld-web",
        provider_key="inworld",
        provider="Inworld AI",
        signal_family="inworld_watermark",
        surface="Inworld Speech Watermark Detector",
        automation="playwright",
        url="https://platform.inworld.ai/detect",
        media_types=("audio",),
        project_evidence=(),
        prompt=None,
        clean_result_note=(
            "Anonymous access stops at the Inworld account gate (indeterminate); continue in the user's "
            "already-authenticated real Chrome only when explicitly authorized, never signing in automatically."
        ),
        account_slots=False,
        network_slots=True,
    ),
    "kling-web": OracleSurface(
        key="kling-web",
        provider_key="kling",
        provider="Kling AI",
        signal_family="kling_blind_watermark",
        surface="Kling AI Content Detection",
        automation="playwright",
        url="https://kling.ai/detection",
        media_types=("image", "video", "audio"),
        project_evidence=("image", "video"),
        prompt=None,
        clean_result_note=(
            'Read the "Invisible watermark" detector row separately from "AIGC metadata" and "C2PA manifest". '
            "On MP4 video, Invisible watermark checks Kling's H.264 SEI tag; on PNG it returns Failed. "
            "Anonymous submission stops at the Kling AI sign-in modal (indeterminate); continue in the user's "
            "already-authenticated real Chrome only when explicitly authorized, never signing in automatically."
        ),
        account_slots=False,
        network_slots=True,
    ),
    "meta-web": OracleSurface(
        key="meta-web",
        provider_key="meta",
        provider="Meta",
        signal_family="content_seal",
        surface="Meta AI identification",
        automation="playwright",
        url="https://www.meta.ai/identification/",
        media_types=("image", "video", "audio"),
        project_evidence=("image", "video"),
        prompt=None,
        clean_result_note=(
            'Record the settled result after "Upload another file" appears; do not reuse stale page text.'
        ),
        account_slots=False,
        network_slots=True,
    ),
    "microsoft-api": OracleSurface(
        key="microsoft-api",
        provider_key="microsoft",
        provider="Microsoft",
        signal_family="invismark",
        surface="Azure Content Provenance Detection API",
        automation="api",
        url=(
            "https://learn.microsoft.com/en-us/rest/api/contentsafety/"
            "content-provenance-operations/detect?view=rest-contentsafety-2026-07-01-preview"
        ),
        media_types=("image", "video", "audio"),
        project_evidence=("image",),
        prompt=None,
        clean_result_note="Record the Watermark result separately from C2PA; the API reads Microsoft signals only.",
        account_slots=True,
        network_slots=True,
    ),
    "microsoft-web": OracleSurface(
        key="microsoft-web",
        provider_key="microsoft",
        provider="Microsoft",
        signal_family="invismark",
        surface="Content Provenance Detection",
        automation="playwright",
        url="https://ai.azure.com/nextgen/validate",
        media_types=("image", "video", "audio"),
        project_evidence=("image",),
        prompt=None,
        clean_result_note=(
            "The public surface renders a clean result as Inconclusive. Record Watermark separately from C2PA."
        ),
        account_slots=False,
        network_slots=True,
    ),
    "openai-api": OracleSurface(
        key="openai-api",
        provider_key="openai",
        provider="OpenAI",
        signal_family="synthid",
        surface="Content Provenance API",
        automation="api",
        url="https://developers.openai.com/api/reference/python/resources/content_provenance_checks/methods/create",
        media_types=("image", "audio"),
        project_evidence=("image",),
        prompt=None,
        clean_result_note=(
            "A not_detected result means no supported OpenAI SynthID was found; it is not a general AI verdict."
        ),
        account_slots=True,
        network_slots=True,
    ),
    "openai-web": OracleSurface(
        key="openai-web",
        provider_key="openai",
        provider="OpenAI",
        signal_family="synthid",
        surface="Content Provenance web verifier",
        automation="playwright",
        url="https://openai.com/verify",
        media_types=("image", "audio"),
        project_evidence=("image",),
        prompt=None,
        clean_result_note=(
            "Read SynthID separately from Content Credentials and preserve throttled or unclear responses."
        ),
        account_slots=False,
        network_slots=True,
    ),
    "resemble-api": OracleSurface(
        key="resemble-api",
        provider_key="resemble",
        provider="Resemble AI",
        signal_family="perth",
        surface="Resemble Watermark Detection API",
        automation="api",
        url="https://docs.resemble.ai/detect/watermark/detect",
        media_types=("audio", "image", "video"),
        project_evidence=(),
        prompt=None,
        clean_result_note=(
            'Record detected for overall_status in {"present", "degraded"}, not_detected for '
            'overall_status == "absent" when coverage_complete is not False, and indeterminate '
            'for "inconclusive" or incomplete audio coverage; preserve the independent synthid boolean separately.'
        ),
        account_slots=True,
        network_slots=True,
    ),
}

PROVIDER_KEYS = frozenset(surface.provider_key for surface in SURFACES.values())

API_KEY_SURFACES: dict[str, tuple[str, str]] = {
    "cartesia-api": ("Cartesia", "CARTESIA_API_KEY"),
    "elevenlabs-api": ("ElevenLabs", "ELEVENLABS_API_KEY"),
    "openai-api": ("OpenAI", "OPENAI_API_KEY"),
    "resemble-api": ("Resemble", "RESEMBLE_API_KEY"),
}


def _surface_order(surface: OracleSurface) -> tuple[bool, str]:
    """Sort API surfaces before Web surfaces, then stabilize by key."""
    return surface.automation != "api", surface.key


def provider_plan(provider_key: str) -> list[OracleSurface]:
    """Return one provider's surfaces in the API-first operator order."""
    if provider_key not in PROVIDER_KEYS:
        raise ValueError(f"unknown provider oracle: {provider_key}")
    surfaces = [surface for surface in SURFACES.values() if surface.provider_key == provider_key]
    return sorted(surfaces, key=_surface_order)


def ordered_surfaces() -> list[OracleSurface]:
    """Return the catalog with every API surface before every Web surface."""
    return sorted(SURFACES.values(), key=_surface_order)


def _automation_keys(automation: str) -> frozenset[str]:
    """Return the surface keys that use one automation kind."""
    return frozenset(key for key, surface in SURFACES.items() if surface.automation == automation)


def _inside(path: Path, parent: Path) -> bool:
    """Return whether resolved PATH is inside resolved PARENT."""
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def _sha256(path: Path) -> str:
    """Hash PATH without loading the complete media file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _pixel_fingerprint(path: Path) -> tuple[str, int, int, str]:
    """Return a bounded-memory RGBA pixel hash, width, height, and format."""
    with Image.open(path) as image:
        image.load()
        # iPhone JPEGs are MPO: a JPEG primary image followed by an HDR gain map.
        # PIL decodes the primary frame, which is what a provider checks.
        image_format = "JPEG" if image.format == "MPO" else image.format
        if image_format not in {"JPEG", "PNG", "WEBP"}:
            raise ValueError(f"unsupported image format: {image_format or 'unknown'}")
        digest = hashlib.sha256()
        digest.update(f"{image.width}x{image.height}:RGBA\0".encode())
        for top in range(0, image.height, 128):
            bottom = min(top + 128, image.height)
            digest.update(image.crop((0, top, image.width, bottom)).convert("RGBA").tobytes())
        return digest.hexdigest(), image.width, image.height, image_format


def _media_type(path: Path) -> str:
    """Classify the conservative media formats used by the project oracles."""
    suffix = path.suffix.lower()
    if suffix in _IMAGE_SUFFIXES:
        return "image"
    if suffix in _VIDEO_SUFFIXES:
        return "video"
    if suffix in _AUDIO_SUFFIXES:
        return "audio"
    raise ValueError(f"unsupported oracle media extension: {suffix or '<none>'}")


def _aware_timestamp(value: str) -> datetime:
    """Parse a timezone-aware ISO-8601 timestamp."""
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("checked_at must be a timezone-aware ISO-8601 timestamp") from error
    if parsed.tzinfo is None:
        raise ValueError("checked_at must be a timezone-aware ISO-8601 timestamp")
    return parsed


def _utc_now() -> str:
    """Return the current UTC timestamp in the manifest's canonical spelling."""
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def load_slots(path: Path) -> dict[str, ExecutionSlot]:
    """Load non-secret execution slots and reject ambiguous routing metadata."""
    raw_document: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_document, dict):
        raise ValueError("slot configuration must be a JSON object")
    document = cast("dict[str, object]", raw_document)
    if document.get("format_version") != 1:
        raise ValueError("unsupported slot configuration format version")
    raw_slots = document.get("slots")
    if not isinstance(raw_slots, list):
        raise ValueError("slot configuration must contain a slots array")
    slot_items = cast("list[object]", raw_slots)
    allowed_fields = {
        "name",
        "surface",
        "account_label",
        "browser_profile",
        "google_account_index",
        "network_label",
        "proxy_url_env",
        "api_key_env",
    }
    slots: dict[str, ExecutionSlot] = {}
    real_browser = _automation_keys("real_browser")
    playwright = _automation_keys("playwright")
    for index, raw_slot in enumerate(slot_items):
        if not isinstance(raw_slot, dict):
            raise ValueError(f"slot {index} must be a JSON object")
        slot = cast("dict[str, object]", raw_slot)
        unknown = set(slot) - allowed_fields
        if unknown:
            raise ValueError(f"slot {index} has unsupported fields: {', '.join(sorted(unknown))}")
        name = slot.get("name")
        surface_key = slot.get("surface")
        network_label = slot.get("network_label")
        account_label = slot.get("account_label")
        browser_profile = slot.get("browser_profile")
        google_account_index = slot.get("google_account_index")
        proxy_url_env = slot.get("proxy_url_env")
        api_key_env = slot.get("api_key_env")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"slot {index} needs a nonempty name")
        if not isinstance(surface_key, str) or surface_key not in SURFACES:
            raise ValueError(f"slot {name} names an unknown surface")
        if not isinstance(network_label, str) or not network_label.strip():
            raise ValueError(f"slot {name} needs a nonempty network_label")
        if account_label is not None and (not isinstance(account_label, str) or not account_label.strip()):
            raise ValueError(f"slot {name} has an invalid account_label")
        if browser_profile is not None and (not isinstance(browser_profile, str) or not browser_profile.strip()):
            raise ValueError(f"slot {name} has an invalid browser_profile")
        if google_account_index is not None and (
            isinstance(google_account_index, bool)
            or not isinstance(google_account_index, int)
            or google_account_index < 0
        ):
            raise ValueError(f"slot {name} has an invalid google_account_index")
        if proxy_url_env is not None and (
            not isinstance(proxy_url_env, str) or re.fullmatch(r"[A-Z][A-Z0-9_]*", proxy_url_env) is None
        ):
            raise ValueError(f"slot {name} has an invalid proxy_url_env")
        if api_key_env is not None and (
            not isinstance(api_key_env, str) or re.fullmatch(r"[A-Z][A-Z0-9_]*", api_key_env) is None
        ):
            raise ValueError(f"slot {name} has an invalid api_key_env")
        if SURFACES[surface_key].account_slots and account_label is None:
            raise ValueError(f"surface {surface_key} requires an account_label")
        if account_label is not None and not SURFACES[surface_key].account_slots:
            raise ValueError(f"surface {surface_key} does not use account slots")
        if surface_key in real_browser and browser_profile is None:
            raise ValueError(f"surface {surface_key} requires a browser_profile")
        if surface_key == "gemini-web" and google_account_index is None:
            raise ValueError("surface gemini-web requires a google_account_index")
        if surface_key != "gemini-web" and google_account_index is not None:
            raise ValueError("only gemini-web uses google_account_index")
        if SURFACES[surface_key].automation == "api" and browser_profile is not None:
            raise ValueError(f"API surface {surface_key} does not use a browser_profile")
        if surface_key not in real_browser and browser_profile is not None:
            raise ValueError("only a real-browser surface uses a browser_profile")
        # A proxy belongs to Playwright pages. Gemini and API calls stay direct.
        if proxy_url_env is not None and surface_key not in playwright:
            raise ValueError(f"surface {surface_key} does not use proxy_url_env")
        if surface_key in API_KEY_SURFACES and api_key_env is None:
            raise ValueError(f"surface {surface_key} requires an api_key_env")
        if surface_key not in API_KEY_SURFACES and api_key_env is not None:
            raise ValueError(f"surface {surface_key} does not use api_key_env")
        if name in slots:
            raise ValueError(f"duplicate slot name: {name}")
        slots[name] = {
            "name": name,
            "surface": surface_key,
            "account_label": account_label,
            "browser_profile": browser_profile,
            "google_account_index": google_account_index,
            "network_label": network_label,
            "proxy_url_env": proxy_url_env,
            "api_key_env": api_key_env,
        }
    return slots


def resolve_slot(surface: str, *, slots_path: Path | None, slot_name: str | None) -> ExecutionSlot | None:
    """Resolve one explicitly selected slot without automatic fallback."""
    if slot_name is None:
        if slots_path is not None:
            raise ValueError("--slots requires --slot")
        return None
    if slots_path is None:
        slots_path = DEFAULT_SLOTS_PATH
    slots = load_slots(slots_path)
    if slot_name not in slots:
        raise ValueError(f"unknown execution slot: {slot_name}")
    slot = slots[slot_name]
    if slot["surface"] != surface:
        raise ValueError(f"slot {slot_name} belongs to {slot['surface']}, not {surface}")
    return slot


def _slot_api_key(
    slot: ExecutionSlot | None,
    *,
    surface_label: str,
    default_var: str,
    env_file: Path,
    environ: Mapping[str, str] = os.environ,
) -> str:
    """Resolve one selected API key without logging or mutating the environment."""
    variable = default_var if slot is None else slot.get("api_key_env")
    if variable is None:
        raise ValueError(f"the selected {surface_label} slot has no api_key_env")
    value = secret_environment(env_file, environ=environ).get(variable)
    if value is not None:
        return value
    raise ValueError(f"{surface_label} API key variable {variable} is missing from the environment and {env_file}")


def surface_api_key(
    surface_key: str,
    slot: ExecutionSlot | None,
    *,
    env_file: Path,
    environ: Mapping[str, str] = os.environ,
) -> str:
    """Resolve one API key for a registered API-key surface without mutating the environment."""
    surface_label, default_var = API_KEY_SURFACES[surface_key]
    return _slot_api_key(
        slot,
        surface_label=surface_label,
        default_var=default_var,
        env_file=env_file,
        environ=environ,
    )


def openai_api_key(
    slot: ExecutionSlot | None,
    *,
    env_file: Path,
    environ: Mapping[str, str] = os.environ,
) -> str:
    """Resolve one selected OpenAI key without logging or mutating the environment."""
    return surface_api_key("openai-api", slot, env_file=env_file, environ=environ)


def secret_environment(
    env_file: Path,
    *,
    environ: Mapping[str, str] = os.environ,
) -> dict[str, str]:
    """Read nonempty dotenv secrets with nonempty process values taking precedence."""
    values: dict[str, str] = {}
    if env_file.is_file():
        from dotenv import dotenv_values

        values.update(
            (name, value.strip())
            for name, value in dotenv_values(env_file).items()
            if isinstance(value, str) and value.strip()
        )
    values.update((name, value.strip()) for name, value in environ.items() if value.strip())
    return values


def microsoft_api_configuration(
    *,
    env_file: Path,
    environ: Mapping[str, str] = os.environ,
) -> tuple[str, str, str, str, str]:
    """Resolve the Azure resources used by Microsoft checks."""
    values = secret_environment(env_file, environ=environ)
    names = (
        "AZURE_CONTENT_SAFETY_ENDPOINT",
        "AZURE_CONTENT_SAFETY_SUBSCRIPTION_ID",
        "AZURE_CONTENT_SAFETY_RESOURCE_GROUP",
        "AZURE_CONTENT_SAFETY_ACCOUNT_NAME",
        "AZURE_ORACLE_STORAGE_RESOURCE_GROUP",
    )
    missing = [name for name in names if name not in values]
    if missing:
        raise ValueError(f"{', '.join(missing)} missing from the environment and {env_file}")
    return cast("tuple[str, str, str, str, str]", tuple(values[name] for name in names))


def _write_json_new(path: Path, payload: object) -> None:
    """Write a JSON document while refusing to replace an existing artifact."""
    if path.exists():
        raise ValueError(f"refusing to overwrite oracle artifact: {path}")
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _replace_json(path: Path, payload: object) -> None:
    """Atomically replace a mutable result document."""
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def _prepare_image(source: Path, upload: Path) -> Preparation:
    """Strip AI metadata into UPLOAD and prove decoded pixels are unchanged."""
    source_pixels, width, height, source_format = _pixel_fingerprint(source)
    from remove_ai_watermarks.metadata import strip_and_verify

    stripped, remaining = strip_and_verify(source, upload, keep_standard=True)
    if remaining:
        fields = ", ".join(sorted(remaining))
        raise RuntimeError(f"refusing oracle batch because AI metadata survived stripping: {fields}")
    upload_pixels, upload_width, upload_height, upload_format = _pixel_fingerprint(stripped)
    if (upload_pixels, upload_width, upload_height, upload_format) != (
        source_pixels,
        width,
        height,
        source_format,
    ):
        raise RuntimeError("refusing oracle batch because metadata stripping changed the decoded pixels")
    return {
        "metadata_stripped": True,
        "pixels_preserved": True,
        "bytes_preserved": _sha256(source) == _sha256(upload),
        "pixel_sha256": source_pixels,
        "width": width,
        "height": height,
        "format": source_format.lower(),
    }


def _compute_audio_stream_sha256(path: Path, ordinal: int) -> str:
    from contextlib import closing

    from remove_ai_watermarks._internal import audio_io

    info = audio_io.probe_audio(path, stream=ordinal)
    digest = hashlib.sha256()
    with closing(audio_io.read_audio(path, info)) as chunks:
        for chunk in chunks:
            digest.update(memoryview(chunk) if chunk.flags.c_contiguous else chunk.tobytes())
    return digest.hexdigest()


def _verify_clean_non_image_upload(upload: Path, *, media_type: str) -> dict[str, str]:
    """Assert zero residual AI metadata or visible marks and hash decoded streams."""
    if media_type == "video":
        from remove_ai_watermarks.video import identify_video
        from remove_ai_watermarks.video_audio import stream_inventory
        from remove_ai_watermarks.video_decode import open_video_capture

        report = identify_video(upload, check_visible=True)
        residuals: list[str] = []
        if report.has_ai_metadata or report.metadata_markers:
            residuals.append(f"metadata={sorted(report.metadata_markers)}")
        if report.invisible_watermark_hints:
            residuals.append(f"hints={list(report.invisible_watermark_hints)}")
        if report.visible_mark is not None or report.visible_detected_frames > 0:
            residuals.append(f"visible_mark={report.visible_mark!r} ({report.visible_detected_frames} frames)")
        if residuals:
            detail = "; ".join(residuals)
            raise RuntimeError(f"refusing oracle batch because video upload retained AI signals: {detail}")

        video_digest = hashlib.sha256()
        cap = open_video_capture(upload)
        if not cap.isOpened():
            raise RuntimeError(f"could not decode video upload for stream hashing: {upload}")
        frame_count = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                video_digest.update(memoryview(frame) if frame.flags.c_contiguous else frame.tobytes())
                frame_count += 1
        finally:
            cap.release()
        if frame_count == 0:
            raise RuntimeError(f"video upload decoded zero frames: {upload}")
        hashes: dict[str, str] = {"video:0": video_digest.hexdigest()}
        audio_streams = [s for s in stream_inventory(upload) if s.get("codec_type") == "audio"]
        for ordinal in range(len(audio_streams)):
            hashes[f"audio:{ordinal}"] = _compute_audio_stream_sha256(upload, ordinal)
        return hashes

    if media_type == "audio":
        from remove_ai_watermarks.audio import identify_audio

        report_a = identify_audio(upload, check_invisible=False)
        if report_a.metadata_markers:
            fields = ", ".join(sorted(report_a.metadata_markers))
            raise RuntimeError(f"refusing oracle batch because audio upload retained AI metadata: {fields}")
        return {"audio:0": _compute_audio_stream_sha256(upload, 0)}

    raise ValueError(f"unsupported non-image media_type: {media_type}")


def assert_no_active_quota_hold(quota_hold_path: Path | None) -> None:
    """Refuse live submission when a recorded modality quota-hold document is active."""
    if quota_hold_path is None:
        return
    resolved = quota_hold_path.expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"quota hold file does not exist: {resolved}")
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"quota hold file must contain a JSON object: {resolved}")
    if raw.get("status") == "active":
        scope = raw.get("scope", "unspecified scope")
        raise RuntimeError(f"refusing oracle submission while quota hold is active ({scope}): {resolved}")


def _prepare_binary(source: Path, upload: Path, *, media_type: str, require_clean_media: bool = False) -> Preparation:
    """Copy video or audio bytes exactly, optionally enforcing clean-upload hygiene."""
    shutil.copyfile(source, upload)
    prep: Preparation = {
        "metadata_stripped": False,
        "pixels_preserved": None,
        "bytes_preserved": True,
        "pixel_sha256": None,
        "width": None,
        "height": None,
        "format": source.suffix.lower().removeprefix("."),
    }
    if require_clean_media:
        prep["stream_hashes"] = _verify_clean_non_image_upload(upload, media_type=media_type)
        prep["hygiene_verified"] = True
    return prep


def prepare_batch(
    surface: str,
    sources: list[Path],
    *,
    output_dir: Path,
    repository_root: Path = REPOSITORY_ROOT,
    slot: ExecutionSlot | None = None,
    require_clean_media: bool = False,
) -> Path:
    """Create a hash-bound, unsubmitted oracle batch outside the repository."""
    if surface not in SURFACES:
        raise ValueError(f"unknown provider oracle surface: {surface}")
    if slot is not None and slot["surface"] != surface:
        raise ValueError(f"slot {slot['name']} belongs to {slot['surface']}, not {surface}")
    if not sources:
        raise ValueError("at least one source is required")
    if _inside(output_dir, repository_root):
        raise ValueError("oracle batches must be written outside the repository")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("output directory must not already contain files")
    output_dir.mkdir(parents=True, exist_ok=True)
    uploads_dir = output_dir / "uploads"
    uploads_dir.mkdir()

    oracle = SURFACES[surface]
    rows: list[BatchRow] = []
    source_hashes: set[str] = set()
    for index, raw_source in enumerate(sources):
        source = raw_source.resolve()
        if not source.is_file():
            raise ValueError(f"oracle source is not a file: {source}")
        media_type = _media_type(source)
        if media_type not in oracle.media_types:
            raise ValueError(f"{surface} tooling does not support {media_type} inputs")
        source_sha256 = _sha256(source)
        if source_sha256 in source_hashes:
            raise ValueError(f"duplicate source bytes: {source}")
        source_hashes.add(source_sha256)
        upload = uploads_dir / f"{index:03d}-{source_sha256[:16]}{source.suffix.lower()}"
        preparation = (
            _prepare_image(source, upload)
            if media_type == "image"
            else _prepare_binary(source, upload, media_type=media_type, require_clean_media=require_clean_media)
        )
        upload_sha256 = _sha256(upload)
        row: BatchRow = {
            "artifact_id": f"{index:03d}-{upload_sha256[:16]}",
            "index": index,
            "source_path": str(source),
            "source_sha256": source_sha256,
            "upload_path": str(upload.relative_to(output_dir)),
            "upload_sha256": upload_sha256,
            "media_type": media_type,
            **preparation,
        }
        rows.append(row)

    manifest: ManifestDocument = {
        "format_version": FORMAT_VERSION,
        "status": "unsubmitted",
        "created_at": _utc_now(),
        "provider": oracle.provider_key,
        "surface": surface,
        "oracle": oracle.to_dict(),
        "slot": slot,
        "row_count": len(rows),
        "rows": rows,
    }
    manifest_path = output_dir / "manifest.json"
    _write_json_new(manifest_path, manifest)
    manifest_sha256 = _sha256(manifest_path)
    digest_path = output_dir / "manifest.sha256"
    digest_path.write_text(f"{manifest_sha256}  manifest.json\n", encoding="utf-8")
    results: ResultsDocument = {
        "format_version": FORMAT_VERSION,
        "manifest_sha256": manifest_sha256,
        "provider": oracle.provider_key,
        "surface": surface,
        "rows": [
            {
                "artifact_id": row["artifact_id"],
                "upload_sha256": row["upload_sha256"],
                "watermark_result": None,
                "provenance_result": None,
                "raw_response": None,
                "checked_at": None,
            }
            for row in rows
        ],
    }
    _write_json_new(output_dir / "results.json", results)
    verify_batch(manifest_path)
    return manifest_path


def load_batch(manifest_path: Path) -> tuple[ManifestDocument, ResultsDocument]:
    """Load and structurally validate one immutable manifest and result file."""
    batch_root = manifest_path.parent
    digest_parts = (batch_root / "manifest.sha256").read_text(encoding="utf-8").split()
    if not digest_parts or _sha256(manifest_path) != digest_parts[0]:
        raise ValueError("manifest hash mismatch")
    raw_manifest: object = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_results: object = json.loads((batch_root / "results.json").read_text(encoding="utf-8"))
    if not isinstance(raw_manifest, dict) or not isinstance(raw_results, dict):
        raise ValueError("oracle manifest and results must be JSON objects")
    manifest = cast("dict[str, object]", raw_manifest)
    results = cast("dict[str, object]", raw_results)
    if manifest.get("format_version") != FORMAT_VERSION or results.get("format_version") != FORMAT_VERSION:
        raise ValueError("unsupported oracle batch format version")
    if manifest.get("provider") not in PROVIDER_KEYS:
        raise ValueError("manifest names an unknown provider")
    surface = manifest.get("surface")
    if not isinstance(surface, str) or surface not in SURFACES:
        raise ValueError("manifest names an unknown oracle surface")
    if SURFACES[surface].provider_key != manifest["provider"]:
        raise ValueError("manifest provider does not match its oracle surface")
    if (
        results.get("provider") != manifest["provider"]
        or results.get("surface") != surface
        or results.get("manifest_sha256") != digest_parts[0]
    ):
        raise ValueError("results do not identify this oracle manifest")
    raw_manifest_rows = manifest.get("rows")
    raw_result_rows = results.get("rows")
    if not isinstance(raw_manifest_rows, list):
        raise ValueError("manifest rows must be a JSON array")
    if not isinstance(raw_result_rows, list):
        raise ValueError("result rows must be a JSON array")
    manifest_rows = cast("list[object]", raw_manifest_rows)
    result_rows = cast("list[object]", raw_result_rows)
    if len(manifest_rows) != manifest.get("row_count"):
        raise ValueError("manifest row count mismatch")
    if len(result_rows) != len(manifest_rows):
        raise ValueError("results row count mismatch")
    if not all(isinstance(row, dict) for row in manifest_rows):
        raise ValueError("manifest rows must be JSON objects")
    if not all(isinstance(row, dict) for row in result_rows):
        raise ValueError("result rows must be JSON objects")
    return cast("ManifestDocument", manifest), cast("ResultsDocument", results)


def verify_batch(manifest_path: Path, *, require_complete: bool = False) -> dict[str, object]:
    """Validate batch hashes, result identities, and recorded verdicts."""
    manifest_path = manifest_path.resolve()
    if _inside(manifest_path.parent, REPOSITORY_ROOT):
        raise ValueError("oracle batches must remain outside the repository")
    manifest, results = load_batch(manifest_path)
    result_counts: Counter[str] = Counter()
    recorded = 0
    for expected, result in zip(manifest["rows"], results["rows"], strict=True):
        source = Path(expected["source_path"])
        upload = manifest_path.parent / expected["upload_path"]
        if _sha256(source) != expected["source_sha256"]:
            raise ValueError(f"source hash mismatch for {expected['artifact_id']}")
        if _sha256(upload) != expected["upload_sha256"]:
            raise ValueError(f"upload hash mismatch for {expected['artifact_id']}")
        identity = (result.get("artifact_id"), result.get("upload_sha256"))
        expected_identity = (expected["artifact_id"], expected["upload_sha256"])
        if identity != expected_identity:
            raise ValueError("result identity differs from the immutable manifest")
        watermark_result = result.get("watermark_result")
        if watermark_result is None:
            if any(result.get(field) is not None for field in ("provenance_result", "raw_response", "checked_at")):
                raise ValueError("partial oracle result row")
            continue
        if watermark_result not in WATERMARK_RESULTS:
            raise ValueError(f"invalid watermark result: {watermark_result!r}")
        if result.get("provenance_result") not in PROVENANCE_RESULTS:
            raise ValueError("invalid or missing provenance result")
        raw_response = result.get("raw_response")
        if not isinstance(raw_response, str) or not raw_response.strip():
            raise ValueError("raw_response must preserve the nonempty verbatim oracle result")
        checked_at = result.get("checked_at")
        if not isinstance(checked_at, str):
            raise ValueError("checked_at must be a timezone-aware ISO-8601 timestamp")
        _aware_timestamp(checked_at)
        recorded += 1
        result_counts[watermark_result] += 1

    complete = recorded == len(manifest["rows"])
    if require_complete and not complete:
        raise ValueError(f"oracle batch is incomplete: {recorded}/{len(manifest['rows'])} results recorded")
    return {
        "provider": manifest["provider"],
        "surface": manifest["surface"],
        "total": len(manifest["rows"]),
        "recorded": recorded,
        "complete": complete,
        "watermark_results": dict(sorted(result_counts.items())),
    }


def record_result(
    manifest_path: Path,
    *,
    artifact_id: str,
    watermark_result: str,
    provenance_result: str,
    raw_response: str,
    checked_at: str,
) -> None:
    """Record one verbatim manual result while refusing to overwrite evidence."""
    verify_batch(manifest_path)
    if watermark_result not in WATERMARK_RESULTS:
        raise ValueError(f"invalid watermark result: {watermark_result!r}")
    if provenance_result not in PROVENANCE_RESULTS:
        raise ValueError(f"invalid provenance result: {provenance_result!r}")
    if not raw_response.strip():
        raise ValueError("raw_response must not be empty")
    _aware_timestamp(checked_at)
    _manifest, results = load_batch(manifest_path.resolve())
    matches = [row for row in results["rows"] if row.get("artifact_id") == artifact_id]
    if len(matches) != 1:
        raise ValueError(f"artifact_id must identify exactly one row: {artifact_id}")
    row = matches[0]
    if row.get("watermark_result") is not None:
        raise ValueError(f"artifact {artifact_id} already has a recorded result")
    row.update(
        {
            "watermark_result": watermark_result,
            "provenance_result": provenance_result,
            "raw_response": raw_response,
            "checked_at": checked_at,
        }
    )
    _replace_json(manifest_path.parent / "results.json", results)
    verify_batch(manifest_path)


def verify_openai(path: Path, *, acknowledge_upload: bool, api_key: str | None) -> object:
    """Call the hardened package adapter, kept as a seam for contract tests."""
    from remove_ai_watermarks.openai_provenance import verify_openai_synthid

    return verify_openai_synthid(path, acknowledge_upload=acknowledge_upload, api_key=api_key)


def verify_microsoft(
    path: Path,
    *,
    content_uri: str,
    endpoint: str,
    subscription_id: str,
    resource_group: str,
    account_name: str,
    storage_resource_group: str,
    acknowledge_upload: bool,
) -> object:
    """Call the direct Microsoft adapter, kept as a seam for contract tests."""
    from provider_oracle_microsoft import verify_microsoft_provenance

    return verify_microsoft_provenance(
        path,
        content_uri=content_uri,
        endpoint=endpoint,
        subscription_id=subscription_id,
        resource_group=resource_group,
        account_name=account_name,
        storage_resource_group=storage_resource_group,
        acknowledge_upload=acknowledge_upload,
    )


def verify_elevenlabs(
    path: Path,
    *,
    acknowledge_upload: bool,
    api_key: str,
    strip_metadata: bool = True,
) -> object:
    """Call the direct ElevenLabs Content Provenance adapter."""
    from provider_oracle_audio_apis import verify_elevenlabs_provenance

    return verify_elevenlabs_provenance(
        path,
        acknowledge_upload=acknowledge_upload,
        api_key=api_key,
        strip_metadata=strip_metadata,
    )


def verify_cartesia(
    path: Path,
    *,
    acknowledge_upload: bool,
    api_key: str,
    strip_metadata: bool = True,
) -> object:
    """Call the direct Cartesia Watermark Detection adapter."""
    from provider_oracle_audio_apis import verify_cartesia_watermark

    return verify_cartesia_watermark(
        path,
        acknowledge_upload=acknowledge_upload,
        api_key=api_key,
        strip_metadata=strip_metadata,
    )


def verify_resemble(
    path: Path,
    *,
    content_uri: str,
    custom_message: str | None = None,
    acknowledge_upload: bool,
    api_key: str,
) -> object:
    """Call the direct Resemble Watermark Detection adapter."""
    from provider_oracle_audio_apis import verify_resemble_watermark

    return verify_resemble_watermark(
        path,
        content_uri=content_uri,
        custom_message=custom_message,
        acknowledge_upload=acknowledge_upload,
        api_key=api_key,
    )


@click.group()
def cli() -> None:
    """Work with every provider watermark oracle used by the project."""


@cli.command("list")
@click.option("--json", "as_json", is_flag=True, help="Emit machine-readable JSON.")
def list_oracles(as_json: bool) -> None:
    """List provider scope, supported media, and verification surfaces."""
    definitions = ordered_surfaces()
    if as_json:
        click.echo(json.dumps([definition.to_dict() for definition in definitions], indent=2, sort_keys=True))
        return
    for definition in definitions:
        media = ",".join(definition.media_types)
        click.echo(f"{definition.key}\t{definition.automation}\t{media}\t{definition.surface}\t{definition.url}")


@cli.command()
@click.argument("provider", type=click.Choice(sorted(PROVIDER_KEYS)))
@click.option("--json", "as_json", is_flag=True, help="Emit machine-readable JSON.")
def plan(provider: str, as_json: bool) -> None:
    """Show the API-first surface order for one provider."""
    definitions = provider_plan(provider)
    has_api = any(definition.automation == "api" for definition in definitions)
    rows = []
    for definition in definitions:
        row = definition.to_dict()
        row["preference"] = "fallback" if has_api and definition.automation != "api" else "primary"
        rows.append(row)
    if as_json:
        click.echo(json.dumps(rows, indent=2, sort_keys=True))
        return
    for row in rows:
        click.echo(f"{row['preference']}\t{row['key']}\t{row['automation']}\t{row['surface']}")
    if len(rows) > 1:
        click.echo("This command only prints the order. After a failure, run the next surface as its own command.")


@cli.command()
@click.argument("surface", type=click.Choice(sorted(SURFACES)))
@click.option("--slots", "slots_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--slot", "slot_name")
def guide(surface: str, slots_path: Path | None, slot_name: str | None) -> None:
    """Print the exact provider-specific workflow."""
    oracle = SURFACES[surface]
    slot = resolve_slot(surface, slots_path=slots_path, slot_name=slot_name)
    click.echo(f"Provider: {oracle.provider}")
    click.echo(f"Surface key: {oracle.key}")
    click.echo(f"Signal: {oracle.signal_family}")
    click.echo(f"Surface: {oracle.surface}")
    click.echo(f"URL: {oracle.url}")
    click.echo(f"Media: {', '.join(oracle.media_types)}")
    if oracle.prompt:
        click.echo(f"Prompt: {oracle.prompt}")
    click.echo(f"Result rule: {oracle.clean_result_note}")
    if slot is not None:
        google_account_index = slot.get("google_account_index")
        proxy_url_env = slot.get("proxy_url_env")
        api_key_env = slot.get("api_key_env")
        click.echo(f"Execution slot: {slot['name']}")
        click.echo(f"Account: {slot['account_label'] or 'not recorded'}")
        click.echo(f"Browser profile: {slot['browser_profile'] or 'not recorded'}")
        if google_account_index is not None:
            click.echo(f"Google account index: {google_account_index}")
        click.echo(f"Network: {slot['network_label']}")
        if proxy_url_env is not None:
            click.echo(f"Proxy environment variable: {proxy_url_env}")
        if api_key_env is not None:
            click.echo(f"API key environment variable: {api_key_env}")
    if oracle.automation == "playwright":
        click.echo("Prepare a batch, then run it with run-web and an explicit upload acknowledgement.")
    elif oracle.automation == "real_browser":
        click.echo("Prepare a batch, then invoke the provider-oracles skill to drive the authenticated Chrome session.")
    elif surface == "microsoft-api":
        click.echo("Run check-microsoft with an HTTPS media URI whose bytes exactly match the local source.")
    elif surface == "elevenlabs-api":
        click.echo("Run check-elevenlabs with --acknowledge-upload and an ELEVENLABS_API_KEY dotenv/slot.")
    elif surface == "cartesia-api":
        click.echo("Run check-cartesia with --acknowledge-upload and a CARTESIA_API_KEY dotenv/slot.")
    elif surface == "resemble-api":
        click.echo(
            "Run check-resemble with an HTTPS media URI matching SOURCE, --acknowledge-upload, "
            "and a RESEMBLE_API_KEY dotenv/slot."
        )
    else:
        click.echo("Prepare files first, submit one file at a time, and preserve the settled response verbatim.")


@cli.command()
@click.argument("config", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--json", "as_json", is_flag=True, help="Emit machine-readable JSON.")
def slots(config: Path, as_json: bool) -> None:
    """List validated account/browser/network execution slots."""
    loaded = load_slots(config)
    ordered = [loaded[name] for name in sorted(loaded)]
    if as_json:
        click.echo(json.dumps(ordered, indent=2, sort_keys=True))
        return
    for slot in ordered:
        google_account_index = slot.get("google_account_index")
        google_index_text = str(google_account_index) if google_account_index is not None else "-"
        click.echo(
            f"{slot['name']}\t{slot['surface']}\t{slot['account_label'] or '-'}\t"
            f"{slot['browser_profile'] or '-'}\t{google_index_text}\t"
            f"{slot['network_label']}\t{slot.get('proxy_url_env') or '-'}\t"
            f"{slot.get('api_key_env') or '-'}"
        )


@cli.command()
@click.argument("surface", type=click.Choice(sorted(SURFACES)))
@click.argument("sources", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--output", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option("--slots", "slots_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--slot", "slot_name")
@click.option(
    "--require-clean-media",
    is_flag=True,
    help="Refuse audio/video uploads carrying AI metadata or visible marks and record stream hashes.",
)
def prepare(
    surface: str,
    sources: tuple[Path, ...],
    output: Path,
    slots_path: Path | None,
    slot_name: str | None,
    require_clean_media: bool,
) -> None:
    """Prepare an immutable provider-oracle batch outside the repository."""
    slot = resolve_slot(surface, slots_path=slots_path, slot_name=slot_name)
    manifest = prepare_batch(
        surface,
        list(sources),
        output_dir=output,
        slot=slot,
        require_clean_media=require_clean_media,
    )
    click.echo(str(manifest))


@cli.command()
@click.argument("manifest", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--artifact-id", required=True)
@click.option("--watermark-result", required=True, type=click.Choice(sorted(WATERMARK_RESULTS)))
@click.option("--provenance-result", required=True, type=click.Choice(sorted(PROVENANCE_RESULTS)))
@click.option("--raw-response", required=True, help="Settled provider response, copied verbatim.")
@click.option("--checked-at", required=True, help="Timezone-aware ISO-8601 timestamp.")
def record(
    manifest: Path,
    artifact_id: str,
    watermark_result: str,
    provenance_result: str,
    raw_response: str,
    checked_at: str,
) -> None:
    """Record one manual result in the batch's mutable results file."""
    record_result(
        manifest,
        artifact_id=artifact_id,
        watermark_result=watermark_result,
        provenance_result=provenance_result,
        raw_response=raw_response,
        checked_at=checked_at,
    )
    click.echo(json.dumps(verify_batch(manifest), sort_keys=True))


@cli.command()
@click.argument("manifest", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--require-complete", is_flag=True, help="Fail when any row has no result.")
def verify(manifest: Path, require_complete: bool) -> None:
    """Verify immutable media and the recorded result document."""
    click.echo(json.dumps(verify_batch(manifest, require_complete=require_complete), sort_keys=True))


@cli.command("run-web")
@click.argument("manifest", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--acknowledge-uploads",
    is_flag=True,
    help="Acknowledge uploads of every unrecorded manifest row to its named provider.",
)
@click.option("--headed/--headless", default=True, help="Show the isolated Playwright browser window.")
@click.option("--timeout", "timeout_seconds", type=click.FloatRange(min=1), default=120.0, show_default=True)
@click.option(
    "--env-file",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path(".env"),
    show_default=True,
    help="Read the selected proxy URL variable from this dotenv file.",
)
@click.option(
    "--quota-hold",
    "quota_hold_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Refuse submission when this modality quota-hold JSON file is active.",
)
def run_web(
    manifest: Path,
    acknowledge_uploads: bool,
    headed: bool,
    timeout_seconds: float,
    env_file: Path,
    quota_hold_path: Path | None,
) -> None:
    """Submit a prepared anonymous Web batch through isolated Playwright."""
    assert_no_active_quota_hold(quota_hold_path)
    from provider_oracle_web import run_web_batch

    report = run_web_batch(
        manifest,
        acknowledge_uploads=acknowledge_uploads,
        headed=headed,
        timeout_seconds=timeout_seconds,
        env_file=env_file,
    )
    click.echo(json.dumps(report, sort_keys=True))


@cli.command("check-openai")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--acknowledge-upload",
    is_flag=True,
    help="Acknowledge exactly one metadata-stripped upload to OpenAI.",
)
@click.option("--slots", "slots_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--slot", "slot_name")
@click.option(
    "--env-file",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path(".env"),
    show_default=True,
    help="Read the selected OpenAI API key variable from this dotenv file.",
)
def check_openai(
    source: Path,
    acknowledge_upload: bool,
    slots_path: Path | None,
    slot_name: str | None,
    env_file: Path,
) -> None:
    """Run one official OpenAI SynthID check through the hardened adapter."""
    if not acknowledge_upload:
        raise click.UsageError("pass --acknowledge-upload to authorize exactly one OpenAI request")
    slot = resolve_slot("openai-api", slots_path=slots_path, slot_name=slot_name)
    api_key = openai_api_key(slot, env_file=env_file)
    result = verify_openai(source, acknowledge_upload=True, api_key=api_key)
    _echo_api_result(result, surface="openai-api", provider_label="OpenAI", slot=slot)


@cli.command("check-microsoft")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--content-uri", required=True, help="Private Azure Blob URI whose bytes exactly match SOURCE.")
@click.option(
    "--acknowledge-upload",
    is_flag=True,
    help="Acknowledge exactly one Microsoft request that fetches the named URI.",
)
@click.option("--slots", "slots_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--slot", "slot_name")
@click.option(
    "--env-file",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path(".env"),
    show_default=True,
    help="Read the Azure Content Safety and Blob resource identities from this dotenv file.",
)
def check_microsoft(
    source: Path,
    content_uri: str,
    acknowledge_upload: bool,
    slots_path: Path | None,
    slot_name: str | None,
    env_file: Path,
) -> None:
    """Run one official Microsoft watermark and C2PA check."""
    if not acknowledge_upload:
        raise click.UsageError("pass --acknowledge-upload to authorize exactly one Microsoft request")
    slot = resolve_slot("microsoft-api", slots_path=slots_path, slot_name=slot_name)
    endpoint, subscription_id, resource_group, account_name, storage_resource_group = microsoft_api_configuration(
        env_file=env_file
    )
    result = verify_microsoft(
        source,
        content_uri=content_uri,
        endpoint=endpoint,
        subscription_id=subscription_id,
        resource_group=resource_group,
        account_name=account_name,
        storage_resource_group=storage_resource_group,
        acknowledge_upload=True,
    )
    _echo_api_result(result, surface="microsoft-api", provider_label="Microsoft", slot=slot)


def _echo_api_result(result: object, *, surface: str, provider_label: str, slot: ExecutionSlot | None) -> None:
    to_dict = getattr(result, "to_dict", None)
    if not callable(to_dict):
        raise RuntimeError(f"{provider_label} oracle returned an unexpected result object")
    raw_payload: object = to_dict()
    if not isinstance(raw_payload, dict):
        raise RuntimeError(f"{provider_label} oracle returned an unexpected result payload")
    payload = cast("dict[str, object]", raw_payload).copy()
    payload["surface"] = surface
    payload["execution_slot"] = slot
    click.echo(json.dumps(payload, indent=2, sort_keys=True))


def _api_check_options(
    provider_label: str, *, allow_keep_metadata: bool = False
) -> Callable[[Callable[..., None]], Callable[..., None]]:
    def _decorate(func: Callable[..., None]) -> Callable[..., None]:
        options: list[Callable[[Callable[..., None]], Callable[..., None]]] = [
            click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path)),
            click.option(
                "--acknowledge-upload",
                is_flag=True,
                help=f"Acknowledge exactly one {provider_label} oracle request.",
            ),
        ]
        if allow_keep_metadata:
            options.append(
                click.option(
                    "--keep-metadata",
                    is_flag=True,
                    help="Send the container bytes unchanged instead of stripping AI metadata before upload.",
                )
            )
        options.extend(
            [
                click.option("--slots", "slots_path", type=click.Path(exists=True, dir_okay=False, path_type=Path)),
                click.option("--slot", "slot_name"),
                click.option(
                    "--env-file",
                    type=click.Path(dir_okay=False, path_type=Path),
                    default=Path(".env"),
                    show_default=True,
                    help=f"Read the selected {provider_label} API key variable from this dotenv file.",
                ),
            ]
        )
        for opt in reversed(options):
            func = opt(func)
        return func

    return _decorate


def _run_audio_api_check(
    source: Path,
    *,
    surface: str,
    provider_label: str,
    acknowledge_upload: bool,
    keep_metadata: bool,
    slots_path: Path | None,
    slot_name: str | None,
    env_file: Path,
    verifier: Callable[..., object],
) -> None:
    if not acknowledge_upload:
        raise click.UsageError(f"pass --acknowledge-upload to authorize exactly one {provider_label} request")
    slot = resolve_slot(surface, slots_path=slots_path, slot_name=slot_name)
    api_key = surface_api_key(surface, slot, env_file=env_file)
    result = verifier(
        source,
        acknowledge_upload=True,
        api_key=api_key,
        strip_metadata=not keep_metadata,
    )
    _echo_api_result(result, surface=surface, provider_label=provider_label, slot=slot)


@cli.command("check-elevenlabs")
@_api_check_options("ElevenLabs", allow_keep_metadata=True)
def check_elevenlabs(
    source: Path,
    acknowledge_upload: bool,
    keep_metadata: bool,
    slots_path: Path | None,
    slot_name: str | None,
    env_file: Path,
) -> None:
    """Run one official ElevenLabs Content Provenance watermark check."""
    _run_audio_api_check(
        source,
        surface="elevenlabs-api",
        provider_label="ElevenLabs",
        acknowledge_upload=acknowledge_upload,
        keep_metadata=keep_metadata,
        slots_path=slots_path,
        slot_name=slot_name,
        env_file=env_file,
        verifier=verify_elevenlabs,
    )


@cli.command("check-cartesia")
@_api_check_options("Cartesia", allow_keep_metadata=True)
def check_cartesia(
    source: Path,
    acknowledge_upload: bool,
    keep_metadata: bool,
    slots_path: Path | None,
    slot_name: str | None,
    env_file: Path,
) -> None:
    """Run one official Cartesia Sonic watermark check."""
    _run_audio_api_check(
        source,
        surface="cartesia-api",
        provider_label="Cartesia",
        acknowledge_upload=acknowledge_upload,
        keep_metadata=keep_metadata,
        slots_path=slots_path,
        slot_name=slot_name,
        env_file=env_file,
        verifier=verify_cartesia,
    )


@cli.command("check-resemble")
@_api_check_options("Resemble")
@click.option("--content-uri", required=True, help="HTTPS media URI whose bytes exactly match SOURCE.")
@click.option(
    "--custom-message",
    default=None,
    help="Optional custom message (1..64 characters) for Resemble image/video watermark checks.",
)
def check_resemble(
    source: Path,
    acknowledge_upload: bool,
    slots_path: Path | None,
    slot_name: str | None,
    env_file: Path,
    content_uri: str,
    custom_message: str | None,
) -> None:
    """Run one official Resemble Perth watermark and auxiliary SynthID check."""
    if not acknowledge_upload:
        raise click.UsageError("pass --acknowledge-upload to authorize exactly one Resemble request")
    slot = resolve_slot("resemble-api", slots_path=slots_path, slot_name=slot_name)
    api_key = surface_api_key("resemble-api", slot, env_file=env_file)
    result = verify_resemble(
        source,
        content_uri=content_uri,
        custom_message=custom_message,
        acknowledge_upload=True,
        api_key=api_key,
    )
    _echo_api_result(result, surface="resemble-api", provider_label="Resemble", slot=slot)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cli()
