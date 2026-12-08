"""The platform comes from the manifest that declared the AI step.

A Magnific Seedream edit of a photo exported from Adobe Lightroom carries an
Adobe-signed ingredient that declares nothing about AI. Scanning every signer in
registry order named it Adobe Firefly; only Magnific's manifest declares the
AI step, so only Magnific may name the platform.
"""

from __future__ import annotations

from typing import Any

from remove_ai_watermarks._internal.c2pa import c2pa_info_from_manifest_store

_COMPOSITE = "http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia"
_GENERATED = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"


def _magnific_over(ingredient: dict[str, Any]) -> dict[str, Any]:
    return {
        "active_manifest": "magnific",
        "manifests": {
            "magnific": {
                "signature_info": {"issuer": "Magnific", "common_name": "Magnific AI Suite"},
                "claim_generator_info": [{"name": "Magnific AI Suite"}],
                "ingredients": [{"relationship": "parentOf", "active_manifest": "parent"}],
                "assertions": [
                    {
                        "label": "c2pa.actions.v2",
                        "data": {
                            "actions": [
                                {"action": "c2pa.opened"},
                                {"action": "c2pa.edited", "digitalSourceType": _COMPOSITE},
                            ]
                        },
                    }
                ],
            },
            "parent": ingredient,
        },
    }


def test_non_ai_adobe_ingredient_does_not_name_the_platform() -> None:
    lightroom = {
        "signature_info": {"issuer": "Adobe Inc.", "common_name": "Adobe Lightroom Classic"},
        "claim_generator_info": [{"name": "Adobe Lightroom Classic"}],
        "assertions": [{"label": "c2pa.actions.v2", "data": {"actions": [{"action": "c2pa.opened"}]}}],
    }

    info = c2pa_info_from_manifest_store(_magnific_over(lightroom))

    assert info["issuer"] == "Magnific, Adobe"
    assert info["ai_issuer"] == "Magnific"


def test_generating_ingredient_keeps_its_signer() -> None:
    google = {
        "signature_info": {"issuer": "Google LLC"},
        "assertions": [
            {
                "label": "c2pa.actions.v2",
                "data": {"actions": [{"action": "c2pa.created", "digitalSourceType": _GENERATED}]},
            }
        ],
    }

    info = c2pa_info_from_manifest_store(_magnific_over(google))

    assert "Google LLC" in info["issuer"]
    assert "ai_issuer" not in info


def test_video_vendor_checks_read_the_generating_signer() -> None:
    # A Gemini clip cut in a Microsoft editor keeps both signers in the chain; the
    # editor's signature must neither confirm a Microsoft mark nor stop Google's
    # manifest from vetoing a Sora mark.
    from remove_ai_watermarks.metadata import platform_from_container_metadata
    from remove_ai_watermarks.video_visible import contradicts_video_provenance, has_microsoft_video_provenance

    chain = {"issuer": "Microsoft Corporation, Google LLC, OpenAI", "source_type": _GENERATED}
    generated = {**chain, "ai_issuer": "Google LLC"}
    assert has_microsoft_video_provenance(chain)
    assert not has_microsoft_video_provenance(generated)
    assert not contradicts_video_provenance("sora", chain)
    assert contradicts_video_provenance("sora", generated)
    assert platform_from_container_metadata(generated) == platform_from_container_metadata(
        {"issuer": "Google LLC", "source_type": _GENERATED}
    )
