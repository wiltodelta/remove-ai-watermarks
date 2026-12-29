"""API rewriting is opt-in and preserves the shared local acceptance boundary."""

import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

import remove_ai_watermarks as raiw
from remove_ai_watermarks import text as lib
from remove_ai_watermarks import text_api as api


@dataclass
class Endpoint:
    url: str = ""
    requests: list[dict] = field(default_factory=list)
    status: int = 200
    body: object = None
    headers: dict[str, str] = field(default_factory=dict)


def completion(content: str, finish: str = "stop", **message: object) -> dict:
    return {"choices": [{"finish_reason": finish, "message": {"role": "assistant", "content": content, **message}}]}


@pytest.fixture
def endpoint() -> Iterator[Endpoint]:
    state = Endpoint()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.requests.append({"path": self.path, "headers": dict(self.headers), "payload": payload})
            body = state.body
            if callable(body):
                body = body(payload)
            if body is None:
                body = completion(payload["messages"][1]["content"].replace("sent", "shipped"))
            raw = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(state.status)
            for name, value in state.headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *_args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    state.url = f"http://127.0.0.1:{server.server_port}/v1"
    thread = Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        assert not thread.is_alive()


def test_endpoint_is_opt_in_and_protected_facts_roundtrip(endpoint: Endpoint, caplog: pytest.LogCaptureFixture) -> None:
    assert raiw.build_text_api_rewriter is lib.build_text_api_rewriter
    assert api.build_text_api_rewriter is lib.build_text_api_rewriter
    caplog.set_level(logging.INFO, logger=api.__name__)
    rewrite = api.build_text_api_rewriter(
        base_url=endpoint.url, model="test-model", api_key="synthetic-secret", max_completion_tokens=75, timeout=5
    )
    assert endpoint.requests == []
    result = lib.remove_text_invisible("The curator Maya sent 12 crates.", rewriter=rewrite)
    assert result.cleaned_text == "The curator Maya shipped 12 crates."
    assert len(endpoint.requests) == 1
    request = endpoint.requests[0]
    assert request["path"] == "/v1/chat/completions"
    assert request["headers"]["Authorization"] == "Bearer synthetic-secret"
    assert request["payload"]["model"] == "test-model"
    assert request["payload"]["max_completion_tokens"] == 75
    assert request["payload"]["stream"] is False
    messages = request["payload"]["messages"]
    assert messages[0]["content"] == lib._TEXT_REWRITE_SYSTEM_PROMPT
    assert "12" not in messages[1]["content"]
    assert "Maya" not in messages[1]["content"]
    assert "[[RAIW_SPAN_" in messages[1]["content"]
    assert "request endpoint=" in caplog.text
    assert "response status=200" in caplog.text
    assert "synthetic-secret" not in caplog.text
    assert "test-model" in caplog.text


@pytest.mark.parametrize("entry", ["api", "invisible", "all"])
@pytest.mark.parametrize(
    ("original", "draft", "expected"),
    [
        pytest.param(
            "The archive team prioritizes the most critical data and takes steps to prevent further decay, "
            "ensuring the most accurate data for ongoing monitoring.",
            "The archive team focuses on the most essential data and takes measures to prevent more decay, "
            "thereby securing data accuracy for continued monitoring.",
            "The archive team prioritizes the most critical data and takes measures to prevent more decay, "
            "thereby ensuring the most accurate data for continued monitoring.",
            id="data-priority",
        ),
        pytest.param(
            "The fitter checks that the frame meets all safety standards and is ready for immediate installation.",
            "The fitter verifies that the frame adheres to all safety regulations "
            "and is prepared for instant installation.",
            "The fitter verifies that the frame adheres to all safety standards "
            "and is prepared for instant installation.",
            id="safety-standards",
        ),
        pytest.param(
            "The technician checks that the hinge matches the spare frames in stock.",
            "The technician verifies compatibility with existing spare frames.",
            "The technician verifies compatibility with spare frames in stock.",
            id="in-stock",
        ),
        pytest.param(
            "The staff follow strict handling and safety protocols to prevent damage during transportation.",
            "The staff adhere to rigorous handling and safety guidelines to avoid transportation damage.",
            "The staff adhere to rigorous handling and safety protocols to avoid transportation damage.",
            id="transport-protocols",
        ),
        pytest.param(
            "The bakery may notify customers about the recall via email, social media, or physical announcements.",
            "The bakery may inform customers about the recall through email, social media, or in-person announcements.",
            "The bakery may inform customers about the recall through email, social media, or physical announcements.",
            id="recall-channel",
        ),
        pytest.param(
            "The attendant checks that there is no significant gap between the label and the wall.",
            "The attendant makes sure there is no noticeable space between the label and the wall.",
            "The attendant makes sure there is no significant space between the label and the wall.",
            id="mounting-gap",
        ),
        pytest.param(
            "The mounting is tested to ensure it will not pull out or move from the wall under normal gallery "
            "viewing conditions.",
            "The mounting is checked to confirm it will not detach or move from the wall under typical gallery "
            "conditions.",
            "The mounting is checked to confirm it will not detach or move from the wall under typical gallery "
            "viewing conditions.",
            id="gallery-viewing",
        ),
        pytest.param(
            "**Stabilizing the Mounting**: Using specialized tools or adhesive, the attendant stabilizes the mounting "
            "system of the label.",
            "Employing specialized tools or adhesive, the attendant secures the label's mounting system.",
            "**Stabilizing the Mounting**: Employing specialized tools or adhesive, the attendant secures the label's "
            "mounting system.",
            id="bold-step-label",
        ),
        pytest.param(
            "**Using a Level**: Employing a tool such as a level, the attendant checks the vertical alignment of "
            "the label.",
            "Using a level, the attendant assesses the label's vertical alignment.",
            "**Using a Level**: Using a tool such as a level, the attendant assesses the label's vertical alignment.",
            id="level-example",
        ),
        pytest.param(
            "Library staff carefully examine the donated atlas.",
            "Library personnel meticulously inspect donated atlases.",
            "Library personnel meticulously inspect the donated atlas.",
            id="donated-atlas-count",
        ),
        pytest.param(
            "Before the gallery opens, the attendant can gently shake the wall-mounted label.",
            "Prior to the gallery's opening, the attendant gently shakes the wall-mounted label.",
            "Prior to the gallery's opening, the attendant can gently shake the wall-mounted label.",
            id="optional-stability-test",
        ),
        pytest.param(
            "This allows her to observe patterns and identify any discrepancies that might need addressing.",
            "This method enables her to detect recurring behaviors and pinpoint any variances "
            "that could require correction.",
            "This method allows her to detect recurring behaviors and pinpoint any variances "
            "that could require correction.",
            id="monitoring-capability",
        ),
        pytest.param(
            "They agree that the walkway should now be directed to the park entrance.",
            "They conclude that the walkway must now be oriented toward the park entrance.",
            "They conclude that the walkway should now be oriented toward the park entrance.",
            id="reported-direction",
        ),
        pytest.param(
            "The clerk contacted the department that handled the original records to investigate.",
            "The clerk reached out to the department responsible for the original records to investigate.",
            "The clerk reached out to the department that handled the original records to investigate.",
            id="file-handling",
        ),
        pytest.param(
            "The inspector's visual and tactile checks reveal wear on the handle.",
            "The inspector\u2019s visual and physical assessments show wear on the handle.",
            "The inspector\u2019s visual and tactile assessments show wear on the handle.",
            id="tactile-inspection",
        ),
        pytest.param(
            "Before loading the tray, the worker ensures the scales on the grader are accurate.",
            "Prior to loading the tray, the worker verifies the precision of the scales.",
            "Prior to loading the tray, the worker verifies the accuracy of the scales.",
            id="instrument-accuracy",
        ),
        pytest.param(
            "The photograph captures the full spectrum of color and variegation.",
            "The image records the complete range of color and variation.",
            "The image records the complete range of color and variegation.",
            id="color-variegation",
        ),
        pytest.param(
            "The photographer must capture the specimen as the light conditions are optimal.",
            "The photographer must seize the specimen when light conditions are at their peak.",
            "The photographer must capture the specimen when light conditions are at their peak.",
            id="photographic-capture",
        ),
        pytest.param(
            "This process contributes to the scientific accuracy of botanical studies.",
            "This method supports the scientific reliability of botanical investigations.",
            "This method supports the scientific accuracy of botanical investigations.",
            id="scientific-accuracy",
        ),
        pytest.param(
            "The new protocol supports the scientific accuracy of acoustical studies.",
            "The revised protocol promotes the scientific precision of acoustical research.",
            "The revised protocol promotes the scientific accuracy of acoustical research.",
            id="scientific-accuracy-of-research",
        ),
        pytest.param(
            "The technician carefully fits each lens on the patient's eye, adjusting for perfect vision.",
            "The technician precisely places each lens on the patient\u2019s eye, "
            "changing the angle to achieve flawless vision.",
            "The technician precisely places each lens on the patient\u2019s eye, "
            "adjusting to achieve flawless vision.",
            id="lens-adjustment-method",
        ),
        pytest.param(
            "The preparation shows the museum's respect for safety and historical accuracy.",
            "The preparation demonstrates the museum's regard for safety and historical precision.",
            "The preparation demonstrates the museum's regard for safety and historical accuracy.",
            id="historical-accuracy",
        ),
        pytest.param(
            "Cataloguing contributes to maintaining the accuracy of historical records.",
            "Cataloguing helps in preserving the precision of historical records.",
            "Cataloguing helps in preserving the accuracy of historical records.",
            id="historical-record-accuracy",
        ),
        pytest.param(
            "The library serves the public by protecting the interests and history of the community.",
            "The library serves residents by safeguarding the community's interests and historical record.",
            "The library serves residents by safeguarding the community's interests and history.",
            id="community-history-scope",
        ),
        pytest.param(
            "The test report explains the importance of accuracy in industrial equipment operation.",
            "The report outlines the necessity of precision in the operation of industrial machinery.",
            "The report outlines the importance of accuracy in the operation of industrial machinery.",
            id="equipment-operation-accuracy",
        ),
        pytest.param(
            "The librarian checks that labeling is professional and accurate to prevent any confusion.",
            "The librarian verifies professional and accurate labeling to minimize confusion.",
            "The librarian verifies professional and accurate labeling to prevent any confusion.",
            id="labeling-prevention",
        ),
        pytest.param(
            "The update contributes to ensuring that the catalog remains accurate and accessible.",
            "This revision helps by guaranteeing the catalog's precision and availability.",
            "This revision helps by guaranteeing that the catalog remains accurate and accessible.",
            id="collection-quality-and-access",
        ),
        pytest.param(
            "The diameter and wall thickness of the sleeve will dictate the size and fit within the case.",
            "The width and wall depth of the sleeve will determine the size and alignment inside the case.",
            "The diameter and wall thickness of the sleeve will determine the size and fit inside the case.",
            id="dimensions-for-fit",
        ),
        pytest.param(
            "The inspector measures the diameter of the housing base and the minimum required support height.",
            "The inspector determines the housing base's diameter and the necessary minimum support height.",
            "The inspector measures the housing base's diameter and the necessary minimum support height.",
            id="base-and-support-measurement",
        ),
        pytest.param(
            "The inspector measures the diameter of the housing base and the minimum required support height.",
            "The inspector records the base diameter of the housing and the lowest acceptable height for support.",
            "The inspector measures the base diameter of the housing and the lowest acceptable height for support.",
            id="base-and-support-measurement-not-recording",
        ),
        pytest.param(
            "The museum is committed to preserving the importance of railway engineering and safety practices.",
            "The museum is committed to safeguarding railway engineering and safety protocols.",
            "The museum is committed to safeguarding the importance of railway engineering and safety protocols.",
            id="engineering-practice-importance",
        ),
        pytest.param(
            "After the inspection, the team confirms that all conditions for safe storage are met, "
            "such as a cool, dry environment.",
            "After inspection, the team verifies that all prerequisites for secure storage are satisfied, "
            "including a cool, arid setting.",
            "After inspection, the team verifies that all prerequisites for secure storage are satisfied, "
            "including a cool, dry setting.",
            id="storage-humidity-qualifier",
        ),
        pytest.param(
            "Upon receipt of parts, the operator must first open them, visually inspecting each part for wear.",
            "Upon obtaining parts, the operator is initially required to unseal them, "
            "conducting a visual examination of each part for wear.",
            "Upon obtaining parts, the operator is initially required to open them, "
            "conducting a visual examination of each part for wear.",
            id="opening-before-inspection",
        ),
        pytest.param(
            "This helps ensure that the repair shop functions smoothly and efficiently.",
            "This helps ensure that the repair shop operates seamlessly and productively.",
            "This helps ensure that the repair shop operates seamlessly and efficiently.",
            id="smooth-operation-efficiency",
        ),
    ],
)
def test_strict_rewrite_repairs_facts_inside_the_first_draft(endpoint, tmp_path, entry, original, draft, expected):
    from click.testing import CliRunner

    from remove_ai_watermarks.cli import main

    source = tmp_path / "source.txt"
    destination = tmp_path / "result.txt"
    source.write_bytes(original.encode())
    endpoint.body = lambda payload: completion(json.dumps([draft]))

    if entry == "api":
        callbacks = api.build_text_api_strict_residual_rewriter(base_url=endpoint.url, model="local")
        assert lib.remove_text_invisible(source, destination, **callbacks).cleaned_text == expected
    else:
        args = [
            "text",
            entry,
            str(source),
            "-o",
            str(destination),
            "--rewriter-backend",
            "ollama",
            "--rewriter-model",
            "local",
            "--ollama-url",
            endpoint.url,
            "--strict-residual",
        ]
        if entry == "all":
            args.append("--invisible")
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
    assert destination.read_bytes() == expected.encode()
    assert source.read_bytes() == original.encode()
    assert len(endpoint.requests) == 1


@pytest.mark.parametrize("entry", ["api", "invisible", "all"])
@pytest.mark.parametrize("refuse", [False, True])
def test_strict_residual_resends_only_restored_sentences(
    endpoint: Endpoint, tmp_path, entry: str, refuse: bool
) -> None:
    from click.testing import CliRunner

    from remove_ai_watermarks.cli import main

    original = "The crew counted 12 crates.\n\nStaff will record the seal number in the log."
    destination = tmp_path / "result.txt"
    source = tmp_path / "source.txt"
    source.write_bytes(original.encode("utf-8"))
    destination.write_bytes(b"existing")
    first = ["The crew counted 13 crates.", "Staff will enter the seal number in the log."]
    result = "The crew tallied 12 crates.\n\nStaff will enter the seal number in the log."
    endpoint.body = lambda payload: completion(
        json.dumps(
            first
            if payload["seed"] == 7291
            else ["The crew tallied 13 crates." if refuse else "The crew tallied 12 crates."]
        ),
        role="assistant",
    )
    if entry == "api":
        callbacks = api.build_text_api_strict_residual_rewriter(base_url=endpoint.url, model="local", seed=7291)
        if refuse:
            with pytest.raises(RuntimeError, match="Strict residual rewrite"):
                lib.remove_text_invisible(source, destination, **callbacks)
        else:
            assert lib.remove_text_invisible(source, destination, **callbacks).cleaned_text == result
    else:
        arguments = [
            "text",
            entry,
            str(source),
            "-o",
            str(destination),
            "--rewriter-backend",
            "ollama",
            "--rewriter-model",
            "local",
            "--ollama-url",
            endpoint.url,
            "--seed",
            "7291",
            "--strict-residual",
        ]
        if entry == "all":
            arguments.append("--invisible")
        cli = CliRunner().invoke(main, arguments)
        assert cli.exit_code == int(refuse), cli.output
    assert destination.read_bytes() == (b"existing" if refuse else result.encode())
    requests = [item["payload"] for item in endpoint.requests]
    assert [item["seed"] for item in requests] == [7291, 84237]
    assert json.loads(requests[1]["messages"][1]["content"])["original"] == ["The crew counted 12 crates."]


@pytest.mark.parametrize("drops_name", [False, True])
def test_strict_residual_retries_contextual_name_veto(endpoint, tmp_path, drops_name):
    source = tmp_path / "source.txt"
    destination = tmp_path / "destination.txt"
    header = "The schedule includes this stop:"
    original = "Willow Creek opens at dusk."
    shortened = "At dusk, Creek opens to visitors."
    source.write_bytes(f"{header}\r\n- {original}".encode())
    destination.write_bytes(b"existing")
    draft_header = "The itinerary lists this stop:"
    corrected = "Willow Creek begins welcoming visitors at dusk."
    assert lib.verify_text_rewrite_facts(original, shortened)
    assert not lib.verify_text_rewrite_facts(f"{header}\n- {original}", f"{draft_header}\n- {shortened}")
    endpoint.body = lambda payload: completion(
        json.dumps([draft_header, shortened] if payload["seed"] == 0 else [shortened if drops_name else corrected]),
        role="assistant",
    )
    callbacks = api.build_text_api_strict_residual_rewriter(base_url=endpoint.url, model="local")
    if drops_name:
        with pytest.raises(RuntimeError, match="document_validator"):
            lib.remove_text_invisible(source, destination, **callbacks)
        assert destination.read_bytes() == b"existing"
    else:
        lib.remove_text_invisible(source, destination, **callbacks)
        assert destination.read_bytes() == f"{draft_header}\r\n- {corrected}".encode()
    assert len(endpoint.requests) == 2
    assert json.loads(endpoint.requests[1]["payload"]["messages"][1]["content"])["original"] == [original]


@pytest.mark.parametrize("suffix", ["...", "\u2026", "\u2026\u201d"])
@pytest.mark.parametrize("refuse", [False, True])
def test_strict_residual_retries_a_new_terminal_ellipsis(endpoint, tmp_path, suffix, refuse):
    original = "The process improves the specimen's appearance and contributes to the study."
    fragment = "The enhancement of the specimen through this technique" + suffix
    revised = "This process improves the specimen's appearance and also contributes to the study."
    endpoint.body = lambda payload: completion(
        json.dumps([fragment if payload["seed"] == 0 or refuse else revised]), role="assistant"
    )
    source = tmp_path / "source.txt"
    destination = tmp_path / "destination.txt"
    source.write_bytes(original.encode())
    destination.write_bytes(b"existing")
    callbacks = api.build_text_api_strict_residual_rewriter(base_url=endpoint.url, model="local")
    if refuse:
        with pytest.raises(RuntimeError, match="Strict residual rewrite"):
            lib.remove_text_invisible(source, destination, **callbacks)
    else:
        lib.remove_text_invisible(source, destination, **callbacks)
    assert destination.read_bytes() == (b"existing" if refuse else revised.encode())
    requests = [item["payload"] for item in endpoint.requests]
    assert [item["seed"] for item in requests] == [0, 84237]
    assert json.loads(requests[1]["messages"][1]["content"])["original"] == [original]


@pytest.mark.parametrize("primary", ["partial", "valid", "invalid", "unresolved", "fallback-invalid"])
def test_strict_residual_fallback_model(endpoint: Endpoint, tmp_path: Path, primary: str) -> None:
    original = ["The crew counted 12 crates.", "Staff recorded 24 boxes."]
    expected = ["The crew tallied 12 crates.", "Staff logged 24 boxes."]
    destination = tmp_path / "result.txt"
    destination.write_bytes(b"existing")

    def respond(payload: dict) -> dict:
        if payload["seed"] == 0:
            return completion(json.dumps(original))
        if payload["model"] == "backup":
            if primary == "fallback-invalid":
                return completion("invalid JSON")
            first = expected[0] if primary == "invalid" else "The crew tallied 13 crates."
            second = "Staff logged 25 boxes." if primary == "unresolved" else expected[1]
            return completion(json.dumps([first, second]))
        if primary == "invalid":
            return completion("invalid JSON")
        second = expected[1] if primary == "valid" else original[1]
        return completion(json.dumps([expected[0], second]))

    endpoint.body = respond
    callbacks = api.build_text_api_strict_residual_rewriter(
        base_url=endpoint.url, model="primary", residual_fallback_model="backup"
    )
    source = "\n\n".join(original)
    if primary in {"unresolved", "fallback-invalid"}:
        with pytest.raises(RuntimeError, match="Strict residual rewrite"):
            lib.remove_text_invisible(source, destination, **callbacks)
        assert destination.read_bytes() == b"existing"
    else:
        result = lib.remove_text_invisible(source, destination, **callbacks)
        assert result.cleaned_text == "\n\n".join(expected)
        assert destination.read_bytes() == result.cleaned_text.encode()

    payloads = [request["payload"] for request in endpoint.requests]
    expected_requests = [("primary", 0), ("primary", 84237)]
    if primary != "valid":
        expected_requests.append(("backup", 84237))
    assert [(payload["model"], payload["seed"]) for payload in payloads] == expected_requests
    for payload in payloads:
        assert json.loads(payload["messages"][1]["content"])["original"] == original


@pytest.mark.parametrize("entry", ["api", "invisible", "all"])
def test_strict_residual_repairs_facts_in_refinement(endpoint, tmp_path, entry):
    from click.testing import CliRunner

    from remove_ai_watermarks.cli import main

    original = "The fitter checks that the frame meets all safety standards and is ready for immediate installation."
    draft = (
        "The fitter verifies that the frame adheres to all safety regulations and is prepared for instant installation."
    )
    expected = draft.replace("regulations", "standards")
    source = tmp_path / "source.txt"
    destination = tmp_path / "result.txt"
    source.write_bytes(original.encode())
    endpoint.body = lambda payload: completion(json.dumps([original if payload["seed"] == 0 else draft]))

    if entry == "api":
        callbacks = api.build_text_api_strict_residual_rewriter(
            base_url=endpoint.url, model="local", residual_fallback_model="backup"
        )
        assert lib.remove_text_invisible(source, destination, **callbacks).cleaned_text == expected
    else:
        args = [
            "text",
            entry,
            str(source),
            "-o",
            str(destination),
            "--rewriter-backend",
            "ollama",
            "--rewriter-model",
            "local",
            "--ollama-url",
            endpoint.url,
            "--strict-residual",
        ]
        if entry == "all":
            args.append("--invisible")
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
    assert destination.read_bytes() == expected.encode()
    assert source.read_bytes() == original.encode()
    assert [(r["payload"]["model"], r["payload"]["seed"]) for r in endpoint.requests] == [
        ("local", 0),
        ("local", 84237),
    ]


@pytest.mark.parametrize("entry", ["api", "invisible", "all"])
@pytest.mark.parametrize("residual_copies_neighbor", [False, True])
def test_strict_residual_rejects_other_source_sentences(endpoint, tmp_path, entry, residual_copies_neighbor):
    from click.testing import CliRunner

    from remove_ai_watermarks.cli import main

    before = ["The clerk arranges the chairs.", "The clerk closes the window."]
    first = "The chairs are arranged by the clerk."
    second = "The window is closed by the clerk."
    source, destination = tmp_path / "source.txt", tmp_path / "result.txt"
    source.write_bytes(" ".join(before).encode())
    destination.write_bytes(b"Existing output.")

    def reply(payload):
        if payload["seed"] == 0:
            return completion(json.dumps([before[0] if residual_copies_neighbor else before[1], second]))
        assert json.loads(payload["messages"][1]["content"])["original"] == [before[0]]
        return completion(json.dumps([before[1] if residual_copies_neighbor else first]))

    endpoint.body = reply
    if entry == "api":
        callbacks = api.build_text_api_strict_residual_rewriter(base_url=endpoint.url, model="local")
        if residual_copies_neighbor:
            with pytest.raises(RuntimeError, match="Strict residual rewrite retained or changed"):
                lib.remove_text_invisible(source, destination, **callbacks)
        else:
            assert lib.remove_text_invisible(source, destination, **callbacks).cleaned_text == f"{first} {second}"
    else:
        args = [
            "text",
            entry,
            str(source),
            "-o",
            str(destination),
            "--rewriter-backend",
            "ollama",
            "--rewriter-model",
            "local",
            "--ollama-url",
            endpoint.url,
            "--strict-residual",
        ]
        if entry == "all":
            args.append("--invisible")
        result = CliRunner().invoke(main, args)
        assert result.exit_code == int(residual_copies_neighbor), result.output
    expected = b"Existing output." if residual_copies_neighbor else f"{first} {second}".encode()
    assert destination.read_bytes() == expected
    assert source.read_bytes() == " ".join(before).encode()
    assert [request["payload"]["seed"] for request in endpoint.requests] == [0, 84237]


def test_strict_residual_repairs_a_fallback_model_response(endpoint, tmp_path):
    original = "The technician checks that the hinge matches the spare frames in stock."
    draft = "The technician verifies compatibility with existing spare frames."
    expected = "The technician verifies compatibility with spare frames in stock."
    destination = tmp_path / "result.txt"
    endpoint.body = lambda payload: completion(json.dumps([draft if payload["model"] == "backup" else original]))
    callbacks = api.build_text_api_strict_residual_rewriter(
        base_url=endpoint.url, model="local", residual_fallback_model="backup"
    )
    assert lib.remove_text_invisible(original, destination, **callbacks).cleaned_text == expected
    assert destination.read_bytes() == expected.encode()
    assert [(r["payload"]["model"], r["payload"]["seed"]) for r in endpoint.requests] == [
        ("local", 0),
        ("local", 84237),
        ("backup", 84237),
    ]


@pytest.mark.parametrize(
    ("original", "draft", "expected"),
    [
        (
            "They then attempt to locate the torn page or the matching sheet, "
            "either by hand or using specialized tools.",
            "Subsequently, they try to find the fragmented page or the appropriate sheet, using special instruments.",
            "They then try to find the torn page or the matching sheet, either by hand or using specialized tools.",
        ),
        (
            "Some torn pages might be salvageable by reattaching the fragments, while others may require "
            "the page to be discarded.",
            "Some torn pages can be repaired by reattaching fragments, whereas others necessitate discarding the page.",
            "Reattaching the fragments might salvage some torn pages, but discarding other torn pages may be required.",
        ),
    ],
)
def test_strict_residual_preserves_atlas_conservation_decisions(endpoint, original, draft, expected):
    endpoint.body = lambda payload: completion(json.dumps([original if payload["seed"] == 0 else draft]))
    callbacks = api.build_text_api_strict_residual_rewriter(base_url=endpoint.url, model="local")
    assert lib.remove_text_invisible(original, **callbacks).cleaned_text == expected
    assert len(endpoint.requests) == 2


@pytest.mark.parametrize(
    ("original", "draft", "expected"),
    [
        (
            "They should confirm that the label does not move or shift during this test.",
            "During this test, the attendant verifies the label remains stationary.",
            "During this test, they should check that the label does not move or shift.",
        ),
        (
            "The wall-mounted label is then carefully opened and hung in place, "
            "in a way that allows the attendant to easily see and read the information.",
            "The wall-mounted label is then gently opened and positioned, "
            "in a manner that enables the attendant to clearly see and read the information.",
            "To allow the attendant to easily see and read the information, the wall-mounted label is then "
            "opened carefully and hung in place.",
        ),
    ],
)
def test_strict_residual_preserves_mounting_action_and_scope(endpoint, original, draft, expected):
    endpoint.body = lambda payload: completion(json.dumps([original if payload["seed"] == 0 else draft]))
    callbacks = api.build_text_api_strict_residual_rewriter(base_url=endpoint.url, model="local")
    assert lib.remove_text_invisible(original, **callbacks).cleaned_text == expected
    assert len(endpoint.requests) == 2


def test_collection_and_prevention_scope_allow_equivalent_wording():
    prevention = "The librarian verifies professional and accurate labeling to prevent any confusion."
    collection = "This revision helps by guaranteeing that the catalog remains accurate and accessible."
    assert lib.verify_text_rewrite_facts(prevention, prevention.replace("prevent any", "avoid"))
    assert lib.verify_text_rewrite_facts(
        collection, "This revision helps by ensuring the catalog's accuracy and accessibility."
    )
    assert not lib.verify_text_rewrite_facts(collection, collection.replace("accessible", "available"))


def test_strict_residual_recasts_conditions_and_purposes_from_the_source(endpoint):
    original = [
        "For two proposals to be considered for separate sessions, their submission dates must not overlap.",
        "The reviewer might also check the 'entry date' or 'approval date' "
        "to confirm both dates are present, ensuring the record stays complete.",
        "The process requires attention to detail to prevent omissions from the inventory.",
    ]
    expected = [
        "The submission dates of two proposals must not overlap "
        "for the proposals to be considered for separate sessions.",
        "To confirm both dates are present, the reviewer might also check the 'entry date' or 'approval date', "
        "ensuring the record stays complete.",
        "To prevent omissions from the inventory, the process requires attention to detail.",
    ]
    endpoint.body = completion(json.dumps(original))
    callbacks = api.build_text_api_strict_residual_rewriter(base_url=endpoint.url, model="local")

    assert lib.remove_text_invisible(" ".join(original), **callbacks).cleaned_text == " ".join(expected)
    assert [request["payload"]["seed"] for request in endpoint.requests] == [0, 84237]
    assert api._recast_retained_source_sentence("The process requires inspectors to prevent omissions.") is None


def test_strict_residual_ranks_recasts_that_keep_the_load_limit_and_record_duty(endpoint):
    original = [
        "A stage technician's role in checking the strength of a pair of brackets before setup "
        "involves several distinct steps.",
        "The operator then applies a weight to the frame to simulate regular handling while ensuring "
        "the weight does not exceed the frame's capacity to avoid damage.",
        "The archivist is also responsible for documenting all measurements and checks to maintain "
        "a comprehensive record of the cabinet's condition.",
    ]
    expected = [
        "A stage technician follows several distinct steps "
        "when checking the strength of a pair of brackets before setup.",
        "The operator then simulates regular handling by applying a weight to the frame while ensuring "
        "the weight does not exceed the frame's capacity to avoid damage.",
        "It is also the archivist's responsibility to document all measurements and checks to maintain "
        "a comprehensive record of the cabinet's condition.",
    ]
    endpoint.body = completion(json.dumps(original))
    callbacks = api.build_text_api_strict_residual_rewriter(base_url=endpoint.url, model="local")

    assert lib.remove_text_invisible(" ".join(original), **callbacks).cleaned_text == " ".join(expected)
    assert [request["payload"]["seed"] for request in endpoint.requests] == [0, 84237]
    assert api._constraint_recast_options(original[1].replace("frame's capacity", "support's capacity")) == ()


@pytest.mark.parametrize("entry", ["api", "invisible", "all"])
def test_strict_residual_repairs_locally_swapped_counts(endpoint, tmp_path, entry):
    from click.testing import CliRunner

    from remove_ai_watermarks.cli import main

    original = ["The team counted 12 crates.", "The team counted 24 boxes."]
    swapped = ["The crew tallied 24 crates.", "The crew tallied 12 boxes."]
    corrected = ["The crew tallied 12 crates.", "The crew tallied 24 boxes."]
    assert lib.verify_text_rewrite_facts(" ".join(original), " ".join(swapped))
    assert all(not lib.verify_text_rewrite_facts(old, new) for old, new in zip(original, swapped, strict=True))
    source = tmp_path / "source.txt"
    destination = tmp_path / "output.txt"
    source.write_bytes(" ".join(original).encode())
    endpoint.body = lambda payload: completion(
        json.dumps(swapped if payload["seed"] == 0 else corrected), role="assistant"
    )

    if entry == "api":
        callbacks = api.build_text_api_strict_residual_rewriter(base_url=endpoint.url, model="local")
        lib.remove_text_invisible(source, destination, **callbacks)
    else:
        arguments = [
            "text",
            entry,
            str(source),
            "-o",
            str(destination),
            "--rewriter-backend",
            "ollama",
            "--rewriter-model",
            "local",
            "--ollama-url",
            endpoint.url,
            "--strict-residual",
        ]
        if entry == "all":
            arguments.append("--invisible")
        result = CliRunner().invoke(main, arguments)
        assert result.exit_code == 0, result.output

    assert destination.read_bytes() == " ".join(corrected).encode()
    requests = [item["payload"] for item in endpoint.requests]
    assert [item["seed"] for item in requests] == [0, 84237]
    assert json.loads(requests[1]["messages"][1]["content"])["original"] == original


@pytest.mark.parametrize("retained", [False, True])
def test_strict_residual_restores_adjacent_reference_and_explicit_next_step(endpoint, retained):
    original = [
        "The technician inspects the metal buckle.",
        "If the buckle appears worn, the technician marks it for replacement.",
        "The instructor then checks the size and shape of each jar to ensure it fits.",
    ]
    draft = [
        "The technician examines the metal buckle.",
        "If a buckle appears worn, the technician flags it for replacement.",
        "To ensure it fits, the instructor checks the size and shape of each jar.",
    ]
    expected = [
        draft[0],
        "If the buckle appears worn, the technician flags it for replacement.",
        "To ensure it fits, the instructor then checks the size and shape of each jar.",
    ]
    endpoint.body = lambda payload: completion(json.dumps(original if retained and payload["seed"] == 0 else draft))
    callbacks = api.build_text_api_strict_residual_rewriter(base_url=endpoint.url, model="local")

    assert lib.remove_text_invisible(" ".join(original), **callbacks).cleaned_text == " ".join(expected)
    assert [item["payload"]["seed"] for item in endpoint.requests] == ([0, 84237] if retained else [0])


def test_strict_residual_repairs_removal_in_a_matched_lifting_clause(endpoint):
    source = "The carpenter sets the clamps beside the panel before lifting the support frame from beneath it."
    draft = "The carpenter positions the clamps beside the panel before removing the support frame from beneath it."
    equivalent = draft.replace("removing", "raising")
    expected = draft.replace("removing", "lifting")
    endpoint.body = completion(json.dumps([draft]))
    callbacks = api.build_text_api_strict_residual_rewriter(base_url=endpoint.url, model="local")

    assert not lib.verify_text_rewrite_facts(source, draft)
    assert not lib.verify_text_rewrite_facts(draft, source)
    assert lib.verify_text_rewrite_facts(source, equivalent)
    assert lib.verify_text_rewrite_facts(source, draft.replace("support frame", "temporary cover"))
    assert lib.remove_text_invisible(source, **callbacks).cleaned_text == expected
    assert len(endpoint.requests) == 1


def test_strict_residual_recasts_a_return_seal_without_swapping_roles(endpoint):
    source = (
        "When a warehouse clerk comes across a return seal that identifies a different crate for a pending order, "
        "their role is to verify this discrepancy before dispatch."
    )
    draft = "Staff check a return seal on a crate that corresponds to a different order before dispatch."
    expected = (
        "A warehouse clerk's role, when they come across a return seal that identifies a different crate "
        "for a pending order, is to verify this discrepancy before dispatch."
    )
    endpoint.body = completion(json.dumps([draft]), role="assistant")
    callbacks = api.build_text_api_strict_residual_rewriter(base_url=endpoint.url, model="local")

    assert lib.remove_text_invisible(source, **callbacks).cleaned_text == expected
    assert [request["payload"]["seed"] for request in endpoint.requests] == [0, 84237]


@pytest.mark.parametrize("entry", ["api", "invisible", "all"])
@pytest.mark.parametrize("initial_mode", ["partial", "copied", "vetoed"])
def test_strict_residual_recasts_supported_sentences_when_model_copies(endpoint, tmp_path, entry, initial_mode):
    from click.testing import CliRunner

    from remove_ai_watermarks.cli import main

    comparison = "The conservator compares the two faces of a warped board before mounting a print."
    seam_comparison = "The sailmaker compares two repaired seams on a sail before folding it."
    readiness = "The usher ensures the battery is charged, the system is turned on, and captioning functions correctly."
    lift = "The technician checks the clamps before lifting the transport harness from underneath the plaque."
    oversight = "This error typically occurs in the context of staff assigning the necessary seals."
    instruction = 'He told them, "Keep the inspection record."'
    copied = [
        "Timing is crucial; the photographer must capture the specimen when the light is optimal.",
        "This process not only enhances the photographs but also contributes to the study.",
        "This ensures the archive team can track which instruments were returned.",
        "To diagnose the fault, Nina and Omar must test the valve at two pressure settings\u2014low and high.",
        "If the motor does not function properly, the mechanic tests the spare belt.",
        "Later, they find a valve that's not working properly.",
        "Once they\u2019ve marked the controls, the supervisor closes the cabinet.",
        lift,
        readiness,
        "The relationship involves the usher's role in welcoming visitors and sharing updates.",
        comparison,
        seam_comparison,
        oversight,
        "The technician prepared the sample tray, ensuring it was clean and free of visible damage.",
        "The track is flat and open, with no obstructions in sight.",
        "This helps the engineer suggest ways to save money on water and electricity.",
        "However, when she was about to place the order, she had to compare the two fasteners.",
        "The technician prepares to compare two labels on trays, a careful task to ensure accurate storage.",
        instruction,
        "Upon confirming the cartons are in good condition, the clerk proceeds to sign the inspection log.",
        "In the dynamic world of a volunteer archive, the clerk records incoming cases.",
        "Before a surveyor's report is available, the archivist must transcribe the inventory.",
        "A theater manager, before choosing whether to repair a faded scarf or retire it, considers several factors.",
        "However, if the scarf is beyond repair and no longer serviceable for the show, "
        "the manager must consider retirement.",
        "The manager discusses this decision with apprentices before the next rehearsal, "
        "ensuring the decision aligns with the show's needs.",
        "They should also double-check that all labels are accounted for before continuing the packing process.",
        "The collaboration between these two clerks not only ensures efficiency but also builds trust.",
        "They assess the extent and condition of the leather.",
        "This procedure involves setting up a baseline of pressure readings to establish normal parameters.",
        "Conditions such as vibration, maintenance needs, or changes in pressure "
        "can trigger a more thorough recalibration process.",
        "Throughout the procedure, regular updates and cooperation among staff are crucial to maintain data integrity.",
        "They evaluate whether the vibration affects the reliability and validity of the sensor data.",
        "A studio engineer flags unstable microphone cables before recording an audition by first inspecting "
        "the cables for any signs of damage or fraying.",
        "The team may decide to repeat the reading, calibrate the gauge, or replace the gauge if it malfunctions.",
        "This systematic procedure ensures that signal drift is identified and addressed effectively, "
        "guaranteeing reliable and accurate readings.",
        "After the supplies have been checked, the store begins restocking the inventory with the correct products.",
        "Once the latch is confirmed to be loose, they submit a detailed request to the maintenance supervisor, "
        "providing specifics about the issue and the timeframe for repair.",
        "The mechanic is responsible for obtaining this approval, communicating the need to the maintenance "
        "department, and coordinating with the supervisor to ensure timely repairs.",
        "The approval process can involve several weeks depending on the nature and severity of the latch issue.",
        "The sign's mounting holes are carefully positioned on the wall, taking care not to damage the wall's finish.",
        "If a matching page isn't available, they consult their knowledge of the ledger "
        "to estimate the page they are looking for.",
        "The archive team prioritizes the most critical data and takes steps to prevent further deterioration.",
        "They then attempt to locate the torn page or the matching sheet, either by hand or using specialized tools.",
    ]
    updated = [
        "The photographer must capture the specimen when the light is optimal; timing is crucial.",
        "This process enhances the photographs and also contributes to the study.",
        "This makes sure that the archive team can keep track of which instruments were returned.",
        "Diagnosing the fault requires Nina and Omar to test the valve at two pressure settings, low and high.",
        "If the motor doesn't function properly, the mechanic tests the spare belt.",
        "Later, they find a valve that is not working properly.",
        "Once they have marked the controls, the supervisor closes the cabinet.",
        "The technician checks the clamps prior to lifting the transport harness from underneath the plaque.",
        "The usher makes sure the battery is charged, the system is turned on, and captioning functions correctly.",
        "The usher's role in this relationship involves welcoming visitors and sharing updates.",
        "The conservator compares the two faces of a warped board prior to mounting a print.",
        "The sailmaker compares two repaired seams on a sail prior to folding it.",
        "Typically, this error occurs in the context of staff assigning the necessary seals.",
        "The technician prepared the sample tray, making sure it was clean and free of visible damage.",
        "The track is flat and open, with no obstructions visible.",
        "This helps the engineer suggest ways to reduce costs for water and electricity.",
        "When she was about to place the order, however, she had to compare the two fasteners.",
        "A careful task to ensure accurate storage is the comparison of two labels on trays, "
        "which the technician prepares to perform.",
        'He said to them, "Keep the inspection record."',
        "After confirming that the cartons are in good condition, the clerk signs the inspection log.",
        "In a volunteer archive's dynamic setting, the clerk records incoming cases.",
        "Prior to the availability of a surveyor's report, the archivist must transcribe the inventory.",
        "Before choosing whether to repair a faded scarf or retire it, a theater manager considers several factors.",
        "If the scarf cannot be repaired and is no longer usable for the show, however, "
        "the manager must consider retiring it.",
        "Before the next rehearsal, the manager discusses this decision with apprentices, "
        "ensuring the decision aligns with the show's needs.",
        "Before resuming the packing process, they should also double-check that all labels are accounted for.",
        "Not only does the collaboration between these two clerks ensure efficiency, but it also builds trust.",
        "They assess the leather's extent and condition.",
        "To establish normal parameters, this procedure involves setting up a baseline of pressure readings.",
        "A more thorough recalibration process can be triggered by conditions such as vibration, "
        "maintenance needs, or changes in pressure.",
        "Regular updates and cooperation among staff are crucial throughout the procedure to maintain data integrity.",
        "They evaluate whether the reliability and validity of the sensor data are affected by the vibration.",
        "Before recording an audition, a studio engineer flags unstable microphone cables by first inspecting "
        "the cables for any signs of damage or fraying.",
        "The team might choose to repeat the reading, calibrate the gauge, or replace the gauge if it malfunctions.",
        "By ensuring that signal drift is identified and addressed effectively, "
        "this systematic procedure guarantees reliable and accurate readings.",
        "The store begins restocking the inventory with the correct products after the supplies have been checked.",
        "They submit a detailed request to the maintenance supervisor after the latch is confirmed to be loose, "
        "providing specifics about the issue and the timeframe for repair.",
        "Obtaining this approval, communicating the need to the maintenance department, and coordinating with the "
        "supervisor to ensure timely repairs are the mechanic's responsibility.",
        "Depending on the nature and severity of the latch issue, the approval process can involve several weeks.",
        "The sign's mounting holes are positioned carefully on the wall, taking care not to damage the wall's finish.",
        "If a matching page isn't available, they draw on what they know about the ledger "
        "to estimate which page they are looking for.",
        "The archive team gives priority to the most critical data and takes steps to prevent further deterioration.",
        "They then try to find the torn page or the matching sheet, either by hand or using specialized tools.",
    ]
    source = tmp_path / "source.txt"
    destination = tmp_path / "result.txt"
    original = [*copied, "The crew records the results."]
    source.write_bytes("\r\n\r\n".join(original).encode())
    rewritten = "The crew logs the results."
    final = "\r\n\r\n".join([*updated, rewritten]).encode()
    draft = list(original)
    residual = [*copied, rewritten]
    if initial_mode == "partial":
        draft[-1] = rewritten
        residual.pop()
    elif initial_mode == "vetoed":
        draft[3] = draft[3].replace("must test", "should test")
        comparison_index = copied.index(comparison)
        draft[comparison_index] = residual[comparison_index] = comparison.replace("compares", "assesses")
        lift_index = copied.index(lift)
        draft[lift_index] = residual[lift_index] = lift.replace(" from underneath the plaque", "")
        readiness_index = copied.index(readiness)
        draft[readiness_index] = residual[readiness_index] = (
            "The usher confirms the battery's charge level, system activation, and proper captioning operation."
        )
        oversight_index = copied.index(oversight)
        draft[oversight_index] = residual[oversight_index] = (
            "Usually, this oversight arises from personnel improperly assigning the required seals."
        )
        instruction_index = copied.index(instruction)
        draft[instruction_index] = residual[instruction_index] = instruction.replace("Keep", "File")
    endpoint.body = lambda payload: completion(json.dumps(draft if payload["seed"] == 7291 else residual))
    if entry == "api":
        options = api.build_text_api_strict_residual_rewriter(base_url=endpoint.url, model="local", seed=7291)
        lib.remove_text_invisible(source, destination, **options)
    else:
        args = [
            "text",
            entry,
            str(source),
            "-o",
            str(destination),
            "--rewriter-backend",
            "ollama",
            "--rewriter-model",
            "local",
            "--ollama-url",
            endpoint.url,
            "--seed",
            "7291",
            "--strict-residual",
        ]
        if entry == "all":
            args.append("--invisible")
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
    assert destination.read_bytes() == final
    requests = [item["payload"] for item in endpoint.requests]
    assert len(requests) == 2
    assert json.loads(requests[1]["messages"][1]["content"])["original"] == original[: len(residual)]


@pytest.mark.parametrize("corrected", ["The crew tallied 12 crates.", None])
@pytest.mark.parametrize("entry", ["api", "invisible", "all"])
@pytest.mark.parametrize(
    "decorated_copy",
    [
        pytest.param("The crew counted \u201c12 crates\u201d.", id="quotes"),
        pytest.param("Original: The crew counted 12 crates.", id="original-label"),
        pytest.param("VERSION 2 : \u201cTHE CREW COUNTED 12 CRATES.\u201d", id="numbered-label"),
    ],
)
def test_strict_residual_rejects_a_surface_only_rewrite(endpoint, tmp_path, corrected, entry, decorated_copy):
    from click.testing import CliRunner

    from remove_ai_watermarks.cli import main

    sentence = "The crew counted 12 crates."
    source = tmp_path / "source.txt"
    destination = tmp_path / "output.txt"
    source.write_bytes(sentence.encode())
    destination.write_bytes(b"existing")
    endpoint.body = lambda payload: completion(
        json.dumps([decorated_copy if payload["seed"] == 0 else corrected or decorated_copy])
    )
    if entry == "api":
        callbacks = api.build_text_api_strict_residual_rewriter(base_url=endpoint.url, model="local")
        if corrected is None:
            with pytest.raises(RuntimeError, match="Strict residual rewrite"):
                lib.remove_text_invisible(source, destination, **callbacks)
        else:
            assert lib.remove_text_invisible(source, destination, **callbacks).cleaned_text == corrected
    else:
        args = [
            "text",
            entry,
            str(source),
            "-o",
            str(destination),
            "--rewriter-backend",
            "ollama",
            "--rewriter-model",
            "local",
            "--ollama-url",
            endpoint.url,
            "--strict-residual",
        ]
        if entry == "all":
            args.append("--invisible")
        result = CliRunner().invoke(main, args)
        assert result.exit_code == (1 if corrected is None else 0), result.output
    assert destination.read_bytes() == (corrected.encode() if corrected else b"existing")
    assert [r["payload"]["seed"] for r in endpoint.requests] == [0, 84237]


def test_strict_residual_preserves_a_genuine_source_label(endpoint):
    original = "Version 2: The crew counted 12 crates."
    rewritten = "Version 2: The crew tallied 12 crates."
    endpoint.body = completion(json.dumps([rewritten]))
    callbacks = api.build_text_api_strict_residual_rewriter(base_url=endpoint.url, model="local")

    assert lib.remove_text_invisible(original, **callbacks).cleaned_text == rewritten
    assert [r["payload"]["seed"] for r in endpoint.requests] == [0]


def test_rewrite_facts_preserve_configurable_capability():
    capability = (
        "These controllers can be programmed to stop the fans automatically, depending on the room temperature."
    )
    possibility = capability.replace("can be", "might be")
    assert not lib.verify_text_rewrite_facts(capability, possibility)
    assert not lib.verify_text_rewrite_facts(possibility, capability)
    assert lib.verify_text_rewrite_facts(possibility, possibility.replace("might be", "may be"))


def test_rewrite_facts_preserve_obligation_with_a_shared_role_subject():
    required = (
        "Workshop staff are the direct custodians and must be knowledgeable about the workshop's specific needs "
        "and the timing of equipment inspections for safe operation."
    )
    advice = required.replace("are the direct custodians and must", "serve as the direct custodians and should")
    assert not lib.verify_text_rewrite_facts(required, advice)
    assert not lib.verify_text_rewrite_facts(advice, required)
    assert lib.verify_text_rewrite_facts(required, advice.replace("should be", "must be"))


def test_rewrite_facts_keep_standalone_and_coordinated_modal_claims_separate():
    action = "be knowledgeable about the workshop's specific needs"
    shared_role = f"The workshop staff are the custodians and should {action}."
    required = f"The workshop staff must {action}. {shared_role}"
    weakened = f"The workshop staff should {action}. {shared_role}"
    assert not lib.verify_text_rewrite_facts(required, weakened)


@pytest.mark.parametrize("entry", ["api", "invisible", "all"])
def test_rewrite_facts_preserve_required_availability_after_a_purpose_clause(endpoint, tmp_path, entry):
    required = (
        "The technician must be available to return with the keys but also able to leave "
        "the office during the hours the manager needs them to work on other tasks, "
        "ensuring the continuity of the maintenance work."
    )
    rephrased = (
        "To maintain continuity of the maintenance work, the technician must be accessible to return with the keys "
        "but also capable of departing the office during the hours the manager requires them to work on other tasks."
    )
    advice = rephrased.replace("must be accessible", "should be accessible")
    assert lib.verify_text_rewrite_facts(required, rephrased)
    assert not lib.verify_text_rewrite_facts(required, advice)
    assert not lib.verify_text_rewrite_facts(advice, required)
    source = tmp_path / "source.txt"
    destination = tmp_path / "result.txt"
    source.write_bytes(required.encode())
    endpoint.body = lambda _payload: completion(json.dumps([advice]))
    if entry == "api":
        callbacks = api.build_text_api_strict_residual_rewriter(base_url=endpoint.url, model="local")
        lib.remove_text_invisible(source, destination, **callbacks)
    else:
        from click.testing import CliRunner

        from remove_ai_watermarks.cli import main

        args = [
            "text",
            entry,
            str(source),
            "-o",
            str(destination),
            "--strict-residual",
            "--rewriter-backend",
            "ollama",
            "--rewriter-model",
            "local",
            "--ollama-url",
            endpoint.url,
        ]
        if entry == "all":
            args.append("--invisible")
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
    assert destination.read_bytes() == rephrased.encode()
    assert source.read_bytes() == required.encode()
    assert len(endpoint.requests) == 1


@pytest.mark.parametrize("corrected", [True, False])
def test_strict_residual_preserves_the_words_of_a_direct_quote(endpoint, tmp_path, corrected):
    source = tmp_path / "source.txt"
    destination = tmp_path / "output.txt"
    original = 'The supervisor said, "We must continue the inspection."'
    altered = 'The supervisor explained, "We must continue the examination."'
    repair = "The supervisor stated, \u201cWe must continue the inspection.\u201d"
    source.write_bytes(original.encode())
    destination.write_bytes(b"earlier result")
    assert lib.verify_text_rewrite_facts(original, repair)
    assert not lib.verify_text_rewrite_facts(original, altered)
    assert not lib.verify_text_rewrite_facts(original, "The supervisor said that we must continue the inspection.")
    endpoint.body = lambda payload: completion(json.dumps([repair if payload["seed"] and corrected else altered]))
    callbacks = api.build_text_api_strict_residual_rewriter(base_url=endpoint.url, model="local")
    if corrected:
        assert lib.remove_text_invisible(source, destination, **callbacks).cleaned_text == repair
    else:
        with pytest.raises(RuntimeError, match="Strict residual rewrite"):
            lib.remove_text_invisible(source, destination, **callbacks)
    assert destination.read_bytes() == (repair.encode() if corrected else b"earlier result")
    assert [r["payload"]["seed"] for r in endpoint.requests] == [0, 84237]


def test_strict_residual_contraction_fallback_leaves_quoted_words_alone():
    assert api._recast_retained_source_sentence("The note reads 'that's not working'.") is None
    assert api._recast_retained_source_sentence('The label says "that\'s not functioning".') is None
    assert api._recast_retained_source_sentence("The log shows \u00abthat\u2019s not operating\u00bb.") is None


def test_unchanged_document_still_fails_when_refiner_cannot_rewrite(tmp_path):
    destination = tmp_path / "result.txt"
    destination.write_bytes(b"existing")

    with pytest.raises(RuntimeError, match="unchanged prose"):
        lib.remove_text_invisible(
            "The crew counted twelve crates.",
            destination,
            document_rewriter=lambda source: source,
            document_validator=lib.verify_text_rewrite_facts,
            document_refiner=lambda source, draft: None,
        )
    assert destination.read_bytes() == b"existing"


def test_api_preserves_locked_technical_text(endpoint: Endpoint) -> None:
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="test-model")
    result = lib.remove_text_invisible("Maya sent 12 crates, tagged `x=1`.", rewriter=rewrite)
    assert result.cleaned_text == "Maya shipped 12 crates, tagged `x=1`."
    assert "Authorization" not in endpoint.requests[0]["headers"]


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b"\xff",
        [],
        {},
        {"choices": []},
        {"choices": [{}, {}]},
        {"choices": completion("Tools require repairs.")["choices"] * 2},
        completion("Tools require repairs.", finish="length"),
        completion("Tools require repairs.", finish="content_filter"),
        completion("Tools require repairs.", finish="tool_calls"),
        completion("Tools require repairs.", refusal="Cannot comply"),
        completion("Tools require repairs.", tool_calls=[{"id": "call"}]),
        completion("Tools require repairs.", function_call={"name": "unexpected"}),
        completion("Tools require repairs.", role="tool"),
        completion(""),
        completion(None),
        completion("Tools need repairs."),
        completion("Инструменты нуждаются в ремонте."),
    ],
)
def test_incomplete_malformed_or_unacceptable_output_is_not_returned(endpoint: Endpoint, body: object) -> None:
    endpoint.body = body
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="test-model")
    with pytest.raises(RuntimeError):
        rewrite("Tools need repairs.")
    assert len(endpoint.requests) == 1


def test_missing_or_invented_fact_is_rejected(endpoint: Endpoint) -> None:
    endpoint.body = completion("The curator Maya shipped 99 crates.")
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="test-model")
    with pytest.raises(RuntimeError, match="acceptance"):
        rewrite("The curator Maya sent 12 crates.")


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        (
            "The west channel had no obstructions during the final inspection.",
            "During the final inspection, the west channel was devoid of obstructions.",
        ),
        (
            "The west channel was devoid of obstructions during the final inspection.",
            "During the final inspection, the west channel had no obstructions.",
        ),
    ],
)
def test_api_preserves_absence_expressed_with_devoid_of(endpoint: Endpoint, source: str, candidate: str) -> None:
    endpoint.body = completion(candidate)
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="test-model")
    assert rewrite(source) == candidate


def test_api_rejects_new_absence_expressed_with_devoid_of(endpoint: Endpoint) -> None:
    endpoint.body = completion("During the final inspection, the west channel was devoid of obstructions.")
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="test-model")
    with pytest.raises(RuntimeError, match="acceptance"):
        rewrite("The west channel had obstructions during the final inspection.")


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        (
            "A seamless transition to the loaner with minimal disruption to service helps maintain "
            "customer satisfaction and business operations.",
            "Customer satisfaction and business operations are maintained by a seamless transition "
            "to the loaner with minimal disruption to service.",
        ),
        (
            "The added filter reduces noise.",
            "The added filter helps reduce noise.",
        ),
        (
            "These records are essential for consistent assembly, as they help maintain the quality "
            "and design standards that are critical for the final product.",
            "Assembly consistency relies heavily on these documents, as they uphold essential quality "
            "and design benchmarks for the finished product.",
        ),
        (
            "The process helps maintain the leaf-press\u2019s functionality by keeping it in optimal condition.",
            "Maintaining the leaf-press\u2019s functionality is achieved through this process, "
            "which keeps it in optimal condition.",
        ),
        (
            "A collaborative effort is key to ensuring a successful edition.",
            "A successful edition is ensured by a collaborative effort.",
        ),
        (
            "To ensure a stable platform, the second support is key.",
            "The second support guarantees a stable platform.",
        ),
    ],
)
def test_api_rejects_changed_contribution_strength(endpoint: Endpoint, source: str, candidate: str) -> None:
    endpoint.body = completion(candidate)
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="test-model")
    with pytest.raises(RuntimeError, match="acceptance"):
        rewrite(source)


def test_key_contribution_preserves_scope_and_limited_matching():
    source = "A collaborative effort is key to ensuring a successful edition."
    assert lib.verify_text_rewrite_facts(source, "Key to ensuring a successful edition is a collaborative effort.")
    assert lib.verify_text_rewrite_facts(source, "To ensure a successful edition, a collaborative effort is key.")
    assert lib.verify_text_rewrite_facts(source, "A clean layout is ensured by a collaborative effort.")
    assert lib.verify_text_rewrite_facts(source, "A successful edition is ensured by the screen printer.")


@pytest.mark.parametrize(
    ("source", "candidate", "valid"),
    [
        ("The filter helps reduce noise.", "The filter helps to reduce noise.", True),
        ("The filter helps reduce noise.", "Noise is helped to be reduced by the filter.", True),
        ("The filter reduces noise.", "Noise is reduced by the filter.", True),
        ("The filter helps reduce noise.", "Noise is reduced by the filter.", False),
        ("The filter helps reduce noise.", "The coating reduces noise.", True),
        ("The filter helps reduce noise.", "The filter reduces vibration.", True),
        ("The filter helps reduce noise.", "The filter might reduce noise.", True),
        (
            "The process helps maintain the press's functionality by keeping the straps dry.",
            "Maintaining the press's functionality is achieved through this process, which keeps the straps dry.",
            False,
        ),
        (
            "Maintaining the press's functionality is achieved through this process, which keeps the straps dry.",
            "The process helps maintain the press's functionality by keeping the straps dry.",
            False,
        ),
        (
            "The process helps maintain the press's functionality by keeping the straps dry.",
            "Maintaining the press's functionality is helped by this process, which keeps the straps dry.",
            True,
        ),
        (
            "The process helps maintain the press's functionality by keeping the straps dry.",
            "Maintaining the press's functionality is achieved through this method, which keeps the straps dry.",
            True,
        ),
        (
            "These records are important for repeatable assembly, as they help maintain quality standards "
            "for the final product.",
            "Repeatable assembly relies on these documents, as they help uphold quality benchmarks "
            "for the finished product.",
            True,
        ),
        (
            "These records are important for repeatable assembly, as they help maintain quality standards "
            "for the final product.",
            "Repeatable assembly relies on the equipment, as they uphold quality standards for the finished product.",
            True,
        ),
        (
            "These records are important for repeatable assembly, as they help maintain quality standards "
            "for the final product.",
            "Repeatable assembly relies on these documents, as they uphold design standards for the finished product.",
            True,
        ),
        (
            "The filter helps reduce noise. The filter reduces noise.",
            "The filter reduces noise.",
            True,
        ),
    ],
)
def test_contribution_strength_is_compared_only_for_matching_claims(source: str, candidate: str, valid: bool) -> None:
    assert lib.verify_text_rewrite_facts(source, candidate) is valid


@pytest.mark.parametrize(
    ("candidate", "valid"),
    [
        ("The engineer assessed the rotor's aerodynamic efficiency.", True),
        ("The engineer assessed the rotor's aerodynamic effectiveness.", False),
        ("The engineer assessed the rotor\u2019s aerodynamic efficacy.", False),
        ("The engineer assessed the propeller's aerodynamic effectiveness.", True),
        ("The engineer assessed the rotor's mechanical effectiveness.", True),
    ],
)
def test_qualified_item_evaluation_preserves_the_metric(candidate: str, valid: bool) -> None:
    source = "The engineer determined the rotor\u2019s aerodynamic efficiency."
    assert lib.verify_text_rewrite_facts(source, candidate) is valid


def test_collaboration_efficiency_assurance_preserves_its_strength():
    source = "The collaboration between these two clerks not only ensures efficiency but also builds trust."
    equivalent = "Not only does the collaboration between these two clerks ensure efficiency, but it also builds trust."
    changed = "The collaboration between these two clerks not only promotes efficiency but also builds trust."
    assert lib.verify_text_rewrite_facts(source, equivalent)
    assert not lib.verify_text_rewrite_facts(source, changed)
    assert not lib.verify_text_rewrite_facts(changed, source)
    assert not lib.verify_text_rewrite_facts(
        source, "The teamwork between these two clerks not only boosts efficiency but also builds trust."
    )


@pytest.mark.parametrize(
    "candidate",
    [
        "The archivist assesses the two faces of a warped board prior to mounting a print.",
        "To protect the artwork, the archivist inspects both faces of a warped board before mounting a print.",
    ],
)
def test_fidelity_requires_pairwise_comparison_of_the_same_physical_faces(candidate: str) -> None:
    source = "The archivist compares the two faces of a warped board before mounting a print."
    assert not lib.verify_text_rewrite_facts(source, candidate)
    assert not lib.verify_text_rewrite_facts(candidate, source)


@pytest.mark.parametrize(
    "candidate",
    [
        "The archivist compares both faces of a warped board prior to mounting a print.",
        "The archivist checks the two faces of a warped board against each other before mounting a print.",
        "The archivist assesses the two faces of a different board before mounting a print.",
        (
            "The archivist assesses the two faces of a warped board before mounting a print. "
            "The archivist compares the two faces of a warped board before mounting a print."
        ),
    ],
)
def test_fidelity_pairwise_guard_abstains_on_unmatched_or_mixed_evidence(candidate: str) -> None:
    source = "The archivist compares the two faces of a warped board before mounting a print."
    assert not lib._changes_pairwise_inspection(source, candidate)


@pytest.mark.parametrize(
    ("candidate", "equivalent"),
    [
        ("The usher checks the battery's charge level.", False),
        ("The usher verifies the charge level of the battery.", False),
        ("To guarantee functionality, the usher verifies the battery's charge.", False),
        ("The usher checks that the battery is charged.", True),
        ("The usher verifies that the battery's charge level is sufficient.", True),
        ("The usher checks the monitor battery's charge level.", True),
    ],
)
def test_battery_charge_verification_preserves_an_explicit_charged_state(candidate: str, equivalent: bool) -> None:
    source = "The usher ensures the battery is charged."
    assert lib.verify_text_rewrite_facts(source, candidate) is equivalent
    assert lib.verify_text_rewrite_facts(candidate, source) is equivalent


@pytest.mark.parametrize(
    ("candidate", "equivalent"),
    [
        ("The technician raises the transport harness from beneath the plaque.", True),
        ("The technician raises the transport harness.", False),
        ("The technician raises the transport harness from above the plaque.", False),
        ("The technician raises the replacement harness.", True),
    ],
)
def test_lifting_preserves_the_stated_origin_of_the_same_object(candidate: str, equivalent: bool) -> None:
    source = "The technician lifts the transport harness from underneath the plaque."
    assert lib.verify_text_rewrite_facts(source, candidate) is equivalent
    assert lib.verify_text_rewrite_facts(candidate, source) is equivalent


@pytest.mark.parametrize(
    ("candidate", "valid"),
    [
        ("Usually, this oversight arises from personnel improperly assigning the required seals.", False),
        ("This error is caused by staff assigning the necessary seals.", False),
        ("Typically, this mistake happens in the context of staff assigning the necessary seals.", True),
        ("This error is caused by staff assigning the necessary labels.", True),
        (
            "This error usually occurs in the context of staff assigning the necessary seals. "
            "This error arises from staff assigning the necessary seals.",
            True,
        ),
    ],
)
def test_fidelity_distinguishes_context_from_cause_for_matching_incidents(candidate: str, valid: bool) -> None:
    source = "This error typically occurs in the context of staff assigning the necessary seals."
    assert lib.verify_text_rewrite_facts(source, candidate) is valid
    assert lib.verify_text_rewrite_facts(candidate, source) is valid


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        ("A film archive receives the reel.", "A video archive receives the reel."),
        (
            "To check the survey, they decided to measure the angle between the east and south markers with a compass.",
            "To check the survey, they used a compass to measure the angle between the east and south markers.",
        ),
    ],
)
def test_api_rejects_changed_medium_or_measurement_phase(endpoint: Endpoint, source: str, candidate: str) -> None:
    endpoint.body = completion(candidate)
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="test-model")
    with pytest.raises(RuntimeError, match="acceptance"):
        rewrite(source)


def test_api_rejects_collapsed_record_alternatives(endpoint: Endpoint) -> None:
    source = "After confirmation, the clerk updates the system or records to reflect the correct crate for the return."
    candidate = "After confirmation, the clerk adjusts the system records to show the correct crate for the return."
    endpoint.body = completion(candidate)
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="test-model")
    with pytest.raises(RuntimeError, match="acceptance"):
        rewrite(source)


@pytest.mark.parametrize(
    ("source", "candidate", "valid"),
    [
        ("The clerk updates the system or records.", "The clerk modifies the records or the system.", True),
        ("The clerk updates the system or records.", "The clerk updates the system and records.", False),
        ("The clerk updates the system records.", "The clerk updates the system or records.", False),
        ("The clerk updates the system records.", "The clerk updates the system and records.", True),
        ("The clerk updates the system or records.", "The clerk updates records.", True),
        ("The clerk updates the system or records.", "The clerk updates the system or records retention policy.", True),
        (
            "The clerk updates the system or records. The manager modifies the system records.",
            "The clerk updates the system records. The manager makes another change.",
            True,
        ),
    ],
)
def test_record_alternatives_are_compared_only_for_explicit_object_phrases(
    source: str, candidate: str, valid: bool
) -> None:
    assert lib.verify_text_rewrite_facts(source, candidate) is valid


def test_api_rejects_certainty_added_to_comparison_purpose(endpoint: Endpoint) -> None:
    source = "The repairer checks the balance wheel and spring to see if they vary from the original."
    candidate = "The repairer inspects the balance wheel and spring to ensure they differ from the original."
    endpoint.body = completion(candidate)
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="test-model")
    with pytest.raises(RuntimeError, match="acceptance"):
        rewrite(source)


@pytest.mark.parametrize(
    ("source", "candidate", "valid"),
    [
        (
            "Nadia examines the seal to find out whether it differs from the drawing.",
            "Nadia checks the seal to ensure that it varies from the drawing.",
            False,
        ),
        (
            "The operator inspects both samples to make sure they differ from the control.",
            "The operator checks both samples to determine if they vary from the control.",
            False,
        ),
        (
            "Nadia examines the seal to see if it differs from the drawing.",
            "Nadia checks the seal to determine whether it varies from the drawing.",
            True,
        ),
        (
            "Nadia examines the seal to see if it differs from the drawing.",
            "Nadia checks the washer to ensure that it varies from the drawing.",
            True,
        ),
        (
            "Nadia examines the seal to see if it differs from the drawing.",
            "Nadia checks the seal to ensure that it varies from the specification.",
            True,
        ),
        (
            "Nadia examines the seal to compare it with the drawing.",
            "Nadia checks the seal to ensure that it varies from the drawing.",
            True,
        ),
    ],
)
def test_comparison_purpose_is_bound_to_matching_objects(source: str, candidate: str, valid: bool) -> None:
    assert lib.verify_text_rewrite_facts(source, candidate) is valid


def test_api_rejects_turning_a_choice_into_required_action(endpoint: Endpoint) -> None:
    source = (
        "The repairer must make the correct decision to either repair the pendulum that does not match the movement "
        "or discard it entirely."
    )
    candidate = (
        "The repairer must be obligated to either restore the pendulum that does not conform to the movement "
        "or eliminate it completely."
    )
    endpoint.body = completion(candidate)
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="test-model")
    with pytest.raises(RuntimeError, match="acceptance"):
        rewrite(source)


@pytest.mark.parametrize(
    ("source", "candidate", "valid"),
    [
        (
            "Rita must be able to decide to either repair the valve or discard it.",
            "Rita must either fix the valve or discard it.",
            False,
        ),
        (
            "Rita must either fix the valve or discard it",
            "Rita must be able to decide to either repair the valve or discard it",
            False,
        ),
        (
            "Rita makes the right decision to either repair the valve or discard it.",
            "Rita chooses to either fix the valve or dispose of it.",
            True,
        ),
        (
            "Rita must be able to choose to either fix the valve or dispose of it.",
            "Rita must either fix the pump or discard it.",
            True,
        ),
        (
            "Rita must be able to choose to either fix the valve that does not match the diagram or dispose of it.",
            "Rita must either fix the valve that does not match the sample or discard it.",
            True,
        ),
        (
            "Rita chooses to either fix the valve or dispose of it. Rita must either fix the valve or discard it.",
            "Rita must either fix the valve or discard it.",
            True,
        ),
    ],
)
def test_repair_choice_requires_matching_object_and_clear_modality(source: str, candidate: str, valid: bool) -> None:
    assert lib.verify_text_rewrite_facts(source, candidate) is valid


def test_api_rejects_replacing_a_safety_assessment_with_permission(endpoint: Endpoint) -> None:
    source = (
        "The clock repairer must diagnose the condition of the movement and determine "
        "whether it is safe or if further repairs are necessary."
    )
    candidate = (
        "The clock repairer must assess the condition of the movement and determine "
        "whether it is permissible to proceed with further repairs."
    )
    endpoint.body = completion(candidate)
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="test-model")
    with pytest.raises(RuntimeError, match="acceptance"):
        rewrite(source)


@pytest.mark.parametrize(
    ("source", "candidate", "valid"),
    [
        (
            "The inspector must determine whether it is permissible to proceed with repairs.",
            "The inspector must determine if it is safe or if repairs are required.",
            False,
        ),
        (
            "The inspector must determine if it is safe or if repairs are required.",
            "The inspector must determine whether it's safe or whether repairs are necessary.",
            True,
        ),
        (
            "The inspector must determine if it is safe or if repairs are required.",
            "The supervisor must determine whether it is permissible to proceed with repairs.",
            True,
        ),
        (
            "The inspector must determine if it is safe or if repairs are required.",
            "The inspector must determine whether it is permissible to proceed with adjustments.",
            True,
        ),
        (
            "The inspector must determine if it is safe or if repairs are required.",
            "The inspector must determine whether it is safe to proceed with repairs.",
            True,
        ),
    ],
)
def test_safety_assessment_distinguishes_permission_for_matching_work(source: str, candidate: str, valid: bool) -> None:
    assert lib.verify_text_rewrite_facts(source, candidate) is valid


def test_api_rejects_replacing_a_maintained_condition_with_improvement(endpoint: Endpoint) -> None:
    source = "This action ensures that the control room remains safe and accessible."
    endpoint.body = completion("This step makes the control room safer and more accessible.")
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="test-model")
    with pytest.raises(RuntimeError, match="acceptance"):
        rewrite(source)


@pytest.mark.parametrize(
    ("source", "candidate", "valid"),
    [
        ("This step makes the bridge more stable.", "This procedure keeps the bridge stable.", False),
        ("This step makes the bridge more stable.", "This procedure makes the bridge more stable.", True),
        ("This action ensures the bridge stays stable.", "This procedure keeps the bridge stable.", True),
        ("This procedure keeps the bridge stable.", "This step makes the foundation more stable.", True),
        ("This procedure keeps the bridge stable.", "This step makes the bridge more accessible.", True),
        ("This procedure keeps the bridge stable.", "This step makes the bridge more stable-looking.", True),
        ("The procedure keeps the bridge stable.", "This step makes the bridge more stable.", True),
        (
            "This action keeps the bridge stable. This step makes the bridge more stable.",
            "This procedure makes the bridge more stable.",
            True,
        ),
    ],
)
def test_maintained_condition_requires_matching_target_and_property(source: str, candidate: str, valid: bool) -> None:
    assert lib.verify_text_rewrite_facts(source, candidate) is valid


def test_api_rejects_replacing_a_physical_condition_with_signs(endpoint: Endpoint) -> None:
    source = "If the pump is powered, the operator must unplug it."
    endpoint.body = completion("When the pump shows signs of power, the operator must unplug it.")
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="test-model")
    with pytest.raises(RuntimeError, match="acceptance"):
        rewrite(source)


@pytest.mark.parametrize(
    ("source", "candidate", "valid"),
    [
        (
            "If the cooling pump shows indications of overheating, stop the motor.",
            "If the cooling pump is overheating, stop the motor.",
            False,
        ),
        (
            "If the inner pipe is leaking, close the valve.",
            "If the inner pipe exhibits signs of leakage, close the valve.",
            False,
        ),
        (
            "If the pump is powered, the operator must unplug it.",
            "When the pump is receiving power, the operator must unplug it.",
            True,
        ),
        (
            "If the pump shows signs of power, the operator must unplug it.",
            "If the pump exhibits indications of power, the operator must unplug it.",
            True,
        ),
        (
            "If the main pump is powered, the operator must unplug it.",
            "If the backup pump shows signs of power, the operator must unplug it.",
            True,
        ),
        (
            "If the pump is powered, the operator must unplug it.",
            "If the pump shows signs of leakage, the operator must unplug it.",
            True,
        ),
        (
            "If the pump is powered, unplug it. If the pump shows signs of power, check the plug.",
            "If the pump shows signs of power, unplug it and check the plug.",
            True,
        ),
    ],
)
def test_physical_condition_evidence_requires_a_matching_unambiguous_frame(
    source: str, candidate: str, valid: bool
) -> None:
    assert lib.verify_text_rewrite_facts(source, candidate) is valid


def test_api_preserves_repair_cafe_as_a_venue(endpoint: Endpoint) -> None:
    source = "The repair cafe organizes workshops and lends test equipment to participants."
    candidate = "The repair shop runs workshops and lends test equipment to participants."
    endpoint.body = completion(candidate)
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="test-model")
    with pytest.raises(RuntimeError, match="acceptance"):
        rewrite(source)


@pytest.mark.parametrize(
    ("source", "candidate", "valid"),
    [
        ("The repair shop stores the tool.", "The repair cafe keeps the tool.", False),
        ("The repair cafes lend tools.", "The repair caf\u00e9s lend tools.", True),
        ("The repair cafe and repair shop share a bench.", "The repair shop shares a bench.", True),
        ("The repair shop shares a bench.", "The workshop shares a bench.", True),
    ],
)
def test_repair_venue_compares_only_unambiguous_types(source: str, candidate: str, valid: bool) -> None:
    assert lib.verify_text_rewrite_facts(source, candidate) is valid


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        ("A film archive receives the reel.", "The reel goes to a film archive."),
        ("The film archive and video archive share a room.", "The video archives share a room."),
        (
            "The team decided to measure the distance between east and south posts with a tape.",
            "The team resolved to measure the distance between east and south posts with a tape.",
        ),
        (
            "The team used a tape to measure the distance between east and south posts.",
            "The team measured the distance between south and east posts with a tape.",
        ),
        (
            "The team decided to measure the distance between east and south posts with a tape.",
            "The team measured the distance between east and north posts with a tape.",
        ),
        (
            "The team decided to measure the distance between east and south posts with a tape.",
            "The team measured the distance between east and south posts with a laser.",
        ),
    ],
)
def test_medium_and_measurement_checks_abstain_or_accept_equivalent_frames(source: str, candidate: str) -> None:
    assert lib.verify_text_rewrite_facts(source, candidate)


@pytest.mark.parametrize("status", [429, 500])
def test_http_failures_do_not_retry_or_expose_credentials(
    endpoint: Endpoint, status: int, caplog: pytest.LogCaptureFixture
) -> None:
    key = 'synthetic-"secret'
    endpoint.status = status
    endpoint.body = {"error": key}
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="test-model", api_key=key)
    with pytest.raises(RuntimeError, match=f"HTTP {status}") as error:
        rewrite("Tools need repairs.")
    assert len(endpoint.requests) == 1
    assert key not in str(error.value)
    assert key not in caplog.text
    assert json.dumps(key)[1:-1] not in caplog.text
    assert "[redacted]" in caplog.text
    assert "test-model" in caplog.text


def test_redirect_does_not_forward_the_request_or_key(endpoint: Endpoint) -> None:
    endpoint.status = 307
    endpoint.headers["Location"] = endpoint.url + "/another"
    endpoint.body = {"redirect": True}
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="test-model", api_key="synthetic-secret")
    with pytest.raises(RuntimeError, match="HTTP 307"):
        rewrite("Tools need repairs.")
    assert len(endpoint.requests) == 1


def test_reflected_credential_is_never_returned(endpoint: Endpoint, caplog: pytest.LogCaptureFixture) -> None:
    endpoint.body = completion("Tools require repairs. synthetic-secret")
    caplog.set_level(logging.INFO, logger=api.__name__)
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="test-model", api_key="synthetic-secret")
    with pytest.raises(RuntimeError, match="configured credential") as error:
        rewrite("Tools need repairs.")
    assert "synthetic-secret" not in caplog.text + str(error.value)


def test_json_escaped_credential_is_never_returned(endpoint: Endpoint) -> None:
    endpoint.body = (
        json.dumps(completion("Tools require repairs. synthetic-secret"))
        .replace("synthetic-secret", r"synthetic-\u0073ecret")
        .encode()
    )
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="test-model", api_key="synthetic-secret")
    with pytest.raises(RuntimeError, match="configured credential"):
        rewrite("Tools need repairs.")


def test_json_escaped_error_credential_is_redacted(endpoint: Endpoint, caplog: pytest.LogCaptureFixture) -> None:
    endpoint.status = 500
    endpoint.body = rb'{"error":"synthetic-\u0073ecret"}'
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="test-model", api_key="synthetic-secret")
    with pytest.raises(RuntimeError, match="HTTP 500"):
        rewrite("Tools need repairs.")
    assert "[redacted]" in caplog.text


@pytest.mark.parametrize(
    "settings",
    [
        {"base_url": "file:///tmp/model"},
        {"base_url": "https://user:secret@example.test/v1"},
        {"base_url": "https://example.test/v1?token=secret"},
        {"base_url": "https://example.test/v1#secret"},
        {"model": ""},
        {"api_key": "secret\r\nInjected: true"},
        {"api_key": "secret\x00"},
        {"max_completion_tokens": True},
        {"max_completion_tokens": 0},
        {"timeout": True},
        {"timeout": 0},
        {"timeout": float("nan")},
    ],
)
def test_invalid_configuration_is_rejected_before_requests(endpoint: Endpoint, settings: dict) -> None:
    values = {"base_url": endpoint.url, "model": "test-model", **settings}
    with pytest.raises(ValueError, match=r"base_url|model|api_key|max_completion_tokens|timeout"):
        api.build_text_api_rewriter(**values)
    assert endpoint.requests == []


def test_missing_language_dependency_is_rejected_before_requests(
    endpoint: Endpoint, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api, "find_spec", lambda _name: None)
    with pytest.raises(RuntimeError, match="text-api"):
        api.build_text_api_rewriter(base_url=endpoint.url, model="test-model")
    assert endpoint.requests == []


def test_default_local_path_does_not_contact_endpoint(endpoint: Endpoint, monkeypatch: pytest.MonkeyPatch) -> None:
    def local_factory(model: str, **options: object):
        assert model == lib.DEFAULT_TEXT_REWRITER_MODEL
        assert options["backend"] == "transformers"
        return lambda text: text.replace("sent", "shipped")

    monkeypatch.setattr(lib, "_build_local_lm_rewriter", local_factory)
    result = lib.remove_text_invisible("Maya sent crates.")
    assert result.cleaned_text == "Maya shipped crates."
    assert endpoint.requests == []


def test_explicit_outer_validator_retains_existing_retry_policy(endpoint: Endpoint) -> None:
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="test-model")
    with pytest.raises(RuntimeError, match="validator rejected"):
        lib.remove_text_invisible("Tools sent crates.", rewriter=rewrite, rewrite_validator=lambda *_args: False)
    assert len(endpoint.requests) == 3


def test_transport_failure_cannot_expose_key(
    endpoint: Endpoint, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise OSError("synthetic-secret")

    monkeypatch.setattr(api.HTTPConnection, "request", fail)
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="test-model", api_key="synthetic-secret")
    with pytest.raises(RuntimeError, match="request failed") as error:
        rewrite("Tools need repairs.")
    assert "synthetic-secret" not in caplog.text + str(error.value)
    assert endpoint.requests == []


def test_api_uses_packaged_language_model_for_same_language_output(endpoint: Endpoint) -> None:
    source = "The volunteers sent fresh fruit to the kitchen, where the staff prepared lunch for the visitors."
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="test-model")
    assert rewrite(source) == source.replace("sent", "shipped")


def test_api_rejects_confident_language_change_within_latin_script(endpoint: Endpoint) -> None:
    source = "The volunteers sent fresh fruit to the kitchen, where the staff prepared lunch for the visitors."
    endpoint.body = completion(
        "Los voluntarios enviaron fruta fresca a la cocina, donde el personal preparo el almuerzo para los visitantes."
    )
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="test-model")
    with pytest.raises(RuntimeError, match="acceptance"):
        rewrite(source)
    assert len(endpoint.requests) == 1


def test_api_uses_membership_guard_after_restoring_fact_tokens(endpoint: Endpoint) -> None:
    endpoint.body = lambda payload: completion(payload["messages"][1]["content"].replace("part of", "critical of"))
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="test-model")
    with pytest.raises(RuntimeError, match="acceptance"):
        rewrite("This blog is part of Transforming Manufacturing.")


def test_document_api_draft_correction_and_review_use_only_two_posts(endpoint, tmp_path):
    draft = ("Staff used the room.", "Guests borrowed books.")
    corrected = ("Guests used the room.", "Readers checked out books.")
    seen = []

    def respond(payload):
        data = json.loads(payload["messages"][1]["content"])
        assert data["original"] == ["Visitors used the room.", "Readers borrowed books."]
        if "rejected" in data:
            assert data["rejected"] == list(draft)
            return completion(json.dumps(corrected))
        return completion(json.dumps(draft))

    def validate(_, candidate):
        seen.append(candidate)
        return candidate.startswith(corrected[0])

    endpoint.body = respond
    rewrite, repair = api.build_text_api_document_rewriters(base_url=endpoint.url, model="test-model")
    assert not endpoint.requests
    output = tmp_path / "output.txt"
    result = lib.remove_text_invisible(
        "Visitors used the room.\r\n\r\n`value = 12`\r\n\r\nReaders borrowed books.",
        output,
        document_rewriter=rewrite,
        document_validator=validate,
        document_repairer=repair,
    )
    assert len(endpoint.requests) == 2
    for request in endpoint.requests:
        prompt = request["payload"]["messages"][0]["content"]
        assert "The input contains exactly 2 prose slots. Output exactly 2 JSON strings." in prompt
    assert seen == ["\r\n\r\n`value = 12`\r\n\r\n".join(parts) for parts in (draft, corrected)]
    assert result.cleaned_text == seen[1]
    assert output.read_bytes() == seen[1].encode()


@pytest.mark.parametrize(
    "response",
    ['["Only one."]', '{"0":"Staff used the room.","1":"Guests borrowed books."}', '[1,"Text"]'],
)
def test_document_api_declines_malformed_slots(endpoint, response):
    endpoint.body = completion(response)
    rewrite, _ = api.build_text_api_document_rewriters(base_url=endpoint.url, model="test-model")
    with pytest.raises(RuntimeError, match="one nonempty string per prose span"):
        rewrite(("Visitors used the room.", "Readers borrowed books."))
    assert len(endpoint.requests) == 1


def test_document_api_can_repair_a_fact_vetoed_by_the_reviewer(endpoint, tmp_path):
    def respond(payload):
        data = json.loads(payload["messages"][1]["content"])
        count = 12 if "rejected" in data else 19
        return completion(json.dumps([f"The team shipped {count} files."]))

    endpoint.body = respond
    rewrite, repair = api.build_text_api_document_rewriters(base_url=endpoint.url, model="test-model")
    output = tmp_path / "output.txt"
    lib.remove_text_invisible(
        "The team sent 12 files.",
        output,
        document_rewriter=rewrite,
        document_validator=lib.verify_text_rewrite_facts,
        document_repairer=repair,
    )
    assert len(endpoint.requests) == 2
    assert output.read_text() == "The team shipped 12 files."


def test_document_api_accepts_retained_slots_without_repair(endpoint):
    endpoint.body = completion('["Guests used the room.","Readers borrowed books."]')
    rewrite, repair = api.build_text_api_document_rewriters(base_url=endpoint.url, model="test-model")
    result = lib.remove_text_invisible(
        "Visitors used the room.\n\nReaders borrowed books.",
        document_rewriter=rewrite,
        document_validator=lambda *_: True,
        document_repairer=repair,
    )
    assert result.rewritten_spans == result.retained_prose_spans == 1
    assert len(endpoint.requests) == 1


@pytest.mark.parametrize("document", [False, True])
def test_api_can_send_max_tokens_without_another_limit_field(endpoint, document):
    settings = {
        "base_url": endpoint.url,
        "model": "test-model",
        "max_completion_tokens": 42,
        "completion_token_field": "max_tokens",
    }
    if document:
        endpoint.body = completion('["Guests used the room."]')
        rewrite_document, _ = api.build_text_api_document_rewriters(**settings)
        rewrite_document(("Visitors used the room.",))
    else:
        endpoint.body = completion("Guests used the room.")
        api.build_text_api_rewriter(**settings)("Visitors used the room.")
    payload = endpoint.requests[0]["payload"]
    assert payload["max_tokens"] == 42
    assert "max_completion_tokens" not in payload
    assert len(endpoint.requests) == 1


def test_api_rejects_unknown_completion_token_field(endpoint):
    with pytest.raises(ValueError, match="completion_token_field"):
        api.build_chat_completion_client(base_url=endpoint.url, model="test-model", completion_token_field="other")
    assert not endpoint.requests


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_document_api_accepts_one_fenced_json_array(endpoint, newline):
    endpoint.body = completion(newline.join((" ```json", '["Guests used the room."]', "```  ")))
    rewrite, _ = api.build_text_api_document_rewriters(base_url=endpoint.url, model="test-model")
    result = lib.remove_text_invisible("Visitors used the room.", document_rewriter=rewrite)
    assert result.cleaned_text == "Guests used the room."


@pytest.mark.parametrize(
    "response",
    [
        'Here is the result:\n```json\n["Text."]\n```',
        '```json\n["Text."]\n```\nMore text',
        '```json\n["Text."]\n```\n```json\n["Other."]\n```',
    ],
)
def test_document_api_rejects_content_outside_single_json_array(endpoint, response):
    endpoint.body = completion(response)
    rewrite, _ = api.build_text_api_document_rewriters(base_url=endpoint.url, model="test-model")
    with pytest.raises(RuntimeError, match="invalid JSON"):
        rewrite(("Visitors used the room.",))


def test_document_api_sends_explicit_recast_and_sampling_settings(endpoint):
    endpoint.body = completion('["Guests used the room."]')
    rewrite, _ = api.build_text_api_document_rewriters(
        base_url=endpoint.url, model="test-model", rewrite_style="recast", temperature=0.0, seed=7291
    )
    assert not endpoint.requests
    assert rewrite(("Visitors used the room.",)) == ("Guests used the room.",)
    request = endpoint.requests[0]["payload"]
    prompt = request["messages"][0]["content"]
    assert "Rewrite every prose slot in fresh wording" in prompt
    assert prompt.index("Rewrite every prose slot") < prompt.index("The input contains exactly 1 prose slots")
    assert request["temperature"] == 0.0
    assert request["seed"] == 7291


def test_document_api_rejects_unknown_rewrite_style(endpoint):
    with pytest.raises(ValueError, match="rewrite_style"):
        api.build_text_api_document_rewriters(base_url=endpoint.url, model="test-model", rewrite_style="other")
    assert not endpoint.requests


def test_sentence_api_preserves_separators_and_sends_fixed_shape_for_repair(endpoint):
    original = ("Dr. Reed uses a ruler.\tThe block is 1.5 meters wide.", "They note the height.")
    drafts = ("Dr. Reed measures with a ruler.", "The block measures 1.5 meters across.", "They record the height.")
    rejected = (drafts[0] + "\t" + drafts[1], drafts[2])

    def respond(payload):
        data = json.loads(payload["messages"][1]["content"])
        assert data["original"] == ["Dr. Reed uses a ruler.", "The block is 1.5 meters wide.", "They note the height."]
        if "rejected" in data:
            assert data["rejected"] == list(drafts)
        options = payload["response_format"]
        assert options["type"] == "json_schema"
        assert options["json_schema"]["strict"] is True
        assert options["json_schema"]["schema"] == {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "minItems": 3,
            "maxItems": 3,
        }
        assert payload["reasoning_effort"] == "none"
        return completion(json.dumps(drafts))

    endpoint.body = respond
    rewrite, repair = api.build_text_api_document_rewriters(
        base_url=endpoint.url,
        model="test-model",
        rewrite_style="sentence",
        structured_output=True,
        disable_reasoning=True,
    )
    assert rewrite(original) == rejected
    assert repair(original, rejected) == rejected
    with pytest.raises(ValueError, match="same sentence slots"):
        repair(original, ("Merged sentence.", "They record the height."))
    assert len(endpoint.requests) == 2


@pytest.mark.parametrize("extra", ["Two sentences. Here.", "Extra\nline", "Extra\rline", "The room empties"])
def test_sentence_api_rejects_changed_boundaries(endpoint, extra):
    endpoint.body = completion(json.dumps([extra, "The door swings shut."]))
    rewrite, _ = api.build_text_api_document_rewriters(
        base_url=endpoint.url, model="test-model", rewrite_style="sentence"
    )
    with pytest.raises(RuntimeError, match="sentence boundary"):
        rewrite(("The room emptied. The door closed.",))
    assert len(endpoint.requests) == 1
    assert "response_format" not in endpoint.requests[0]["payload"]


@pytest.mark.parametrize("style", ["standard", "recast", "sentence"])
def test_document_api_keeps_step_labels_out_of_rewrite_and_repair_requests(endpoint, style):
    original = ("**Equipment Check**:\tThe clerk checks the gauge.", "The clerk logs the reading.")
    rejected = ("**Wrong Label**: The clerk inspects the gauge.", "The clerk records the reading.")
    expected = ("**Equipment Check**:\tThe clerk examines the gauge.", "The clerk records the reading.")
    endpoint.body = completion(json.dumps(["The clerk examines the gauge.", "The clerk records the reading."]))
    rewrite, repair = api.build_text_api_document_rewriters(
        base_url=endpoint.url, model="test-model", rewrite_style=style
    )

    actual = rewrite(original), repair(original, rejected)
    sent = [json.loads(request["payload"]["messages"][1]["content"]) for request in endpoint.requests]
    assert sent == [
        {"original": ["The clerk checks the gauge.", "The clerk logs the reading."]},
        {
            "original": ["The clerk checks the gauge.", "The clerk logs the reading."],
            "rejected": ["The clerk inspects the gauge.", "The clerk records the reading."],
        },
    ]
    assert actual == (expected, expected)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            "The ventilation monitor is a crucial tool that ensures air quality during rehearsals, "
            "allowing for prompt alerts to technicians.",
            "The ventilation monitor is a crucial tool for ensuring air quality during rehearsals "
            "and for allowing prompt alerts to technicians.",
            id="tool-purpose",
        ),
        pytest.param(
            "When the backup cabinet is not available, the technician checks the main cabinet to see if it is open.",
            "When the backup cabinet is not available, the technician checks whether the main cabinet is open.",
            id="conditional-check",
        ),
        pytest.param(
            "**Audit Trail**:\tIt supports archive procedures, ensuring that each transfer has a recorded time.",
            "**Audit Trail**:\tBy supporting archive procedures, it ensures that each transfer has a recorded time.",
            id="labeled-assurance",
        ),
        pytest.param(
            "**Equipment Log**:  It allows for tracking inspection history, as some instruments may need "
            "to be recalibrated after transport.",
            "**Equipment Log**:  It allows inspection history to be tracked, as some instruments may need "
            "to be recalibrated after transport.",
            id="labeled-tracking",
        ),
        pytest.param(
            "The steps required for this procedure typically include checking the main gauge, then the backup gauge, "
            "and logging both readings.",
            "Typically, the steps required for this procedure include checking the main gauge, then the backup gauge, "
            "and logging both readings.",
            id="required-sequence",
        ),
        pytest.param(
            "The clerk might verbally check with a manager or a technician to confirm the address "
            "before proceeding with shipment.",
            "Before proceeding with shipment, the clerk might verbally check with a manager or a technician "
            "to confirm the address.",
            id="optional-verbal-check",
        ),
        pytest.param(
            "This ensures there are no conflicting entries and minimizes transcription errors.",
            "This makes sure there are no conflicting entries and minimizes transcription errors.",
            id="negative-assurance",
        ),
        pytest.param(
            "With both fixtures verified, the technician moves the assembly to a dry area.",
            "Once both fixtures are verified, the technician moves the assembly to a dry area.",
            id="paired-prerequisite",
        ),
        pytest.param(
            "**Move Assembly**:\tWith both fixtures verified, the technician moves the assembly to a dry area.",
            "**Move Assembly**:\tOnce both fixtures are verified, the technician moves the assembly to a dry area.",
            id="labeled-paired-prerequisite",
        ),
        pytest.param(
            "The hatch can still close, but the catch is loose and the hatch is no longer secure.",
            "Although the hatch can still close, the catch is loose and the hatch is no longer secure.",
            id="retained-capability-contrast",
        ),
        pytest.param(
            "A gauge is used to check for pressure stability and ensures the valve is closed.",
            "Using a gauge to check for pressure stability ensures the valve is closed.",
            id="retained-tool-check-outcome",
        ),
        pytest.param(
            "The librarian prepares the reading kits, which are then distributed to the workshop leaders.",
            "The librarian prepares the reading kits, and they are then distributed to the workshop leaders.",
            id="retained-preparation-and-distribution",
        ),
        pytest.param(
            "The coordinator must also be aware of practical conditions, such as packages that may need tracing.",
            "Practical conditions that the coordinator must also be aware of include packages that may need tracing.",
            id="retained-practical-condition-examples",
        ),
        pytest.param(
            "The clerk must double-check the badges to ensure that every visitor is listed.",
            "To ensure that every visitor is listed, the clerk must double-check the badges.",
            id="retained-required-second-check",
        ),
    ],
)
def test_strict_residual_recasts_retained_relations(endpoint, tmp_path, source, expected):
    source_file = tmp_path / "original.txt"
    output_file = tmp_path / "output.txt"
    source_file.write_bytes((source + "\r\n").encode())
    endpoint.body = lambda payload: completion(json.dumps(json.loads(payload["messages"][1]["content"])["original"]))
    callbacks = api.build_text_api_strict_residual_rewriter(base_url=endpoint.url, model="test-model")

    lib.remove_text_invisible(source_file, output_file, **callbacks)

    assert output_file.read_bytes() == (expected + "\r\n").encode()
    assert len(endpoint.requests) == 2


@pytest.mark.parametrize(
    ("draft", "expected"),
    [
        (
            "The spare pump, situated in the same location as the inlet door sensor, remains ready for use.",
            "The spare pump, situated in the same area as the inlet door, remains ready for use.",
        ),
        (
            "Positioned in the same area, the spare pump remains ready for use.",
            "Positioned in the same area as the inlet door, the spare pump remains ready for use.",
        ),
    ],
)
def test_strict_residual_restores_linked_location_to_its_original_object(endpoint, tmp_path, draft, expected):
    source = tmp_path / "source.txt"
    output = tmp_path / "output.txt"
    source.write_text("The spare pump, located in the same area as the inlet door, remains on standby.")
    endpoint.body = completion(json.dumps([draft]))
    callbacks = api.build_text_api_strict_residual_rewriter(base_url=endpoint.url, model="test-model")

    lib.remove_text_invisible(source, output, **callbacks)

    assert output.read_text() == expected
    assert len(endpoint.requests) == 1


@pytest.mark.parametrize(
    ("source", "draft", "expected", "calls"),
    [
        pytest.param(
            "**Incident Note**:\tIt provides a clear and verifiable record of the incident, which can be useful "
            "for documentation and review.",
            "Providing a verifiable record of the incident, it is valuable for documentation and review purposes.",
            "**Incident Note**:\tProviding a clear and verifiable record of the incident, it can be useful "
            "for documentation and review purposes.",
            1,
            id="record-quality-and-modality",
        ),
        pytest.param(
            "It helps maintain a maintenance log, showing when the check occurred, who initiated it, "
            "and any actions taken.",
            "Contributing to a maintenance log, it details when the check occurred, who initiated it, "
            "and any subsequent actions.",
            "Contributing to a maintenance log, it details when the check occurred, who initiated it, "
            "and any actions taken.",
            1,
            id="log-action-scope",
        ),
        pytest.param(
            "This event triggers a sequence of actions, such as warning lights, beeps, and announcements.",
            "Following the opening event, a series of actions, including warning lights, beeps, "
            "and announcements, are initiated.",
            "This event triggers a sequence that can include warning lights, beeps, and announcements.",
            2,
            id="event-trigger",
        ),
    ],
)
def test_strict_residual_restores_record_facts(endpoint, tmp_path, source, draft, expected, calls):
    source_file = tmp_path / "source.txt"
    output = tmp_path / "output.txt"
    source_file.write_bytes((source + "\r\n").encode())
    endpoint.body = completion(json.dumps([draft]))
    callbacks = api.build_text_api_strict_residual_rewriter(base_url=endpoint.url, model="test-model")

    lib.remove_text_invisible(source_file, output, **callbacks)

    assert output.read_bytes() == (expected + "\r\n").encode()
    assert len(endpoint.requests) == calls


@pytest.mark.parametrize("stage", [["invisible"], ["all", "--invisible"]])
@pytest.mark.parametrize("rewrite_spans", [False, True])
def test_cli_ollama_restores_exact_markdown_step_labels(endpoint, tmp_path, stage, rewrite_spans):
    from click.testing import CliRunner

    from remove_ai_watermarks.cli import main

    source = tmp_path / "source.txt"
    output = tmp_path / "output.txt"
    source.write_bytes(
        b"1. **Equipment Check**:\tThe clerk checks the gauge.\r\n\r\n"
        b"2. **Log Entry**:  The clerk logs the reading.\r\n"
    )
    endpoint.body = completion(json.dumps(["The clerk examines the gauge.", "The clerk records the reading."]))
    result = CliRunner().invoke(
        main,
        [
            "text",
            *stage,
            str(source),
            "-o",
            str(output),
            "--rewriter-backend",
            "ollama",
            "--rewriter-model",
            "test-model",
            "--ollama-url",
            endpoint.url,
            "--strict-residual",
            *(["--rewrite-spans"] if rewrite_spans else []),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output.read_bytes() == (
        b"1. **Equipment Check**:\tThe clerk examines the gauge.\r\n\r\n"
        b"2. **Log Entry**:  The clerk records the reading.\r\n"
    )
    assert len(endpoint.requests) == 1
    payload = json.loads(endpoint.requests[0]["payload"]["messages"][1]["content"])
    assert payload == {"original": ["The clerk checks the gauge.", "The clerk logs the reading."]}


def test_sentence_api_restores_numeric_quote_and_original_separators(endpoint):
    marker = "[[RAIW_QUOTE_0]]"
    endpoint.body = completion(json.dumps([f"The clerk reads {marker}.", "It locates the cabinet.", "Log it."]))
    rewrite, _ = api.build_text_api_document_rewriters(
        base_url=endpoint.url, model="test-model", rewrite_style="sentence", structured_output=True
    )

    assert rewrite(("**Label**:\tThe clerk sees “Shelf \uff15.”  This locates the cabinet.\r\nRecord it.",)) == (
        "**Label**:\tThe clerk reads “Shelf \uff15.”  It locates the cabinet.\r\nLog it.",
    )
    request = endpoint.requests[0]["payload"]
    assert json.loads(request["messages"][1]["content"]) == {
        "original": [f"The clerk sees {marker}.", "This locates the cabinet.", "Record it."],
        "protected_quotes": {marker: "A fixed quoted identifier"},
    }
    schema = request["response_format"]["json_schema"]["schema"]
    assert schema["minItems"] == schema["maxItems"] == 3


@pytest.mark.parametrize(
    "reply",
    [
        ["The tag is visible.", "Find the cabinet."],
        ["The tag is visible.", "Find [[RAIW_QUOTE_0]]."],
        ["The tag reads [[RAIW_QUOTE_0]]?", "Find the cabinet."],
        ["The tag reads [[RAIW_QUOTE_0]]. [[RAIW_QUOTE_0]].", "Find the cabinet."],
        ['The tag reads [[RAIW_QUOTE_0]]. "Case 9" appears nearby.', "Find the cabinet."],
    ],
)
def test_sentence_api_rejects_changed_numeric_quote_protocol(endpoint, reply):
    endpoint.body = completion(json.dumps(reply))
    rewrite, _ = api.build_text_api_document_rewriters(
        base_url=endpoint.url, model="test-model", rewrite_style="sentence"
    )
    with pytest.raises(RuntimeError, match="numeric quotation"):
        rewrite(('The tag reads "Shelf 5." Find the cabinet.',))


def test_schema_rejection_does_not_retry_without_schema(endpoint):
    endpoint.status = 400
    rewrite, _ = api.build_text_api_document_rewriters(
        base_url=endpoint.url, model="test-model", structured_output=True
    )
    with pytest.raises(RuntimeError, match="HTTP 400"):
        rewrite(("Visitors used the room.",))
    assert len(endpoint.requests) == 1


@pytest.mark.parametrize("stage", [["invisible"], ["all", "--invisible"]])
@pytest.mark.parametrize("strict", [False, True])
def test_cli_local_ollama_uses_document_sentence_api(endpoint, tmp_path, stage, strict, monkeypatch):
    from click.testing import CliRunner

    from remove_ai_watermarks.cli import main

    source = tmp_path / "article.txt"
    output = tmp_path / "result.txt"
    source.write_bytes(b"Readers visit the library.\tIt closes at noon. \r\n\r\nThe library is quiet.\r\n")
    endpoint.body = completion('["People visit the library.", "It shuts at noon.", "The library remains quiet."]')
    original_connection = api.HTTPConnection
    timeouts = []

    def connect(*args, **kwargs):
        timeouts.append(kwargs["timeout"])
        return original_connection(*args, **kwargs)

    monkeypatch.setattr(api, "HTTPConnection", connect)
    result = CliRunner().invoke(
        main,
        [
            "text",
            *stage,
            str(source),
            "-o",
            str(output),
            "--rewriter-backend",
            "ollama",
            "--rewriter-model",
            "local-test",
            "--ollama-url",
            endpoint.url,
            "--ollama-timeout",
            "420",
            "--seed",
            "7291",
            *(["--strict-residual"] if strict else []),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output.read_bytes() == b"People visit the library.\tIt shuts at noon. \r\n\r\nThe library remains quiet.\r\n"
    assert len(endpoint.requests) == 1
    assert timeouts == [420]
    assert "Authorization" not in endpoint.requests[0]["headers"]
    assert endpoint.requests[0]["payload"]["seed"] == 7291
    assert endpoint.requests[0]["payload"]["response_format"]["type"] == "json_schema"


@pytest.mark.parametrize("stage", [["invisible"], ["all", "--invisible"]])
def test_cli_ollama_rewrite_spans_allows_new_sentence_boundaries(endpoint, tmp_path, stage):
    from click.testing import CliRunner

    from remove_ai_watermarks.cli import main

    source = tmp_path / "article.md"
    output = tmp_path / "result.md"
    original = b"# Library\r\n\r\nReaders borrow 12 books. The branch closes at noon. \r\n"
    source.write_bytes(original)
    output.write_bytes(b"existing")
    command = ["text", *stage, str(source), "-o", str(output), "--rewrite-spans"]
    runner = CliRunner()

    unsupported = runner.invoke(main, command)
    assert unsupported.exit_code == 2
    assert "requires --rewriter-backend ollama" in unsupported.output
    command.extend(["--rewriter-backend", "ollama", "--rewriter-model", "local-test", "--ollama-url", endpoint.url])
    endpoint.body = completion('["Readers borrow 12 books, and the branch closes at noon."]')
    result = runner.invoke(main, command)
    assert result.exit_code == 0, result.output
    accepted = b"# Library\r\n\r\nReaders borrow 12 books, and the branch closes at noon. \r\n"
    assert output.read_bytes() == accepted
    assert source.read_bytes() == original
    assert len(endpoint.requests) == 1
    payload = endpoint.requests[0]["payload"]
    assert json.loads(payload["messages"][1]["content"])["original"] == [
        "Readers borrow 12 books. The branch closes at noon."
    ]
    assert payload["response_format"]["json_schema"]["schema"]["maxItems"] == 1

    endpoint.body = completion('["Readers borrow 17 books, and the branch closes at noon."]')
    refusal = runner.invoke(main, command)
    assert refusal.exit_code == 1
    assert "document_validator" in refusal.output
    assert output.read_bytes() == accepted


@pytest.mark.parametrize("entry", ["api", "invisible", "all"])
@pytest.mark.parametrize(
    ("original", "equivalent", "changed"),
    [
        pytest.param(
            "The operator measures the voltage.\r\nThe technician records the readings.",
            "The voltage is measured by the operator.\r\nThe readings are recorded by the technician.",
            "The voltage is measured by the technician.\r\nThe readings are recorded by the operator.",
            id="swapped-actors",
        ),
        pytest.param(
            "The clerk measures the voltage and the technician records the reading.",
            "The voltage is measured by the clerk, and the reading is recorded by the technician.",
            "The voltage is measured by the technician, and the reading is recorded by the clerk.",
            id="swapped-coordinated-actors",
        ),
        pytest.param(
            "Once the root cause is identified, the lead replaces the faulty tester with the new one.",
            "Once the root cause is identified, the faulty tester is replaced by the lead with the new one.",
            "Once the root cause is identified, the lead replaces the new one with the faulty tester.",
            id="reversed-replacement",
        ),
        pytest.param(
            "The community instrument desk ensures compliance with safety standards by adhering to a thorough "
            "and systematic check process that not only identifies but also mitigates potential hazards, "
            "thereby maintaining the integrity of the community's electronic systems.",
            "The community instrument desk's adherence to a thorough and systematic check process that not only "
            "identifies but also mitigates potential hazards ensures compliance with safety standards, "
            "thereby maintaining the integrity of the community's electronic systems.",
            "To ensure compliance with safety standards and maintain the integrity of the community's electronic "
            "systems, the community instrument desk employs a thorough and systematic check process that not "
            "only identifies but also mitigates potential hazards.",
            id="result-becomes-purpose",
        ),
        pytest.param(
            "Additionally, the technician checks that the drawer is supported, verifying that the tray moves freely.",
            "In addition, the technician verifies that the drawer is supported, "
            "also checking that the tray moves freely.",
            "It is additionally verified by the technician that the drawer is supported so that the tray moves freely.",
            id="verification-becomes-outcome",
        ),
        pytest.param(
            "The casing is carefully examined for cracks or dents.",
            "The casing is examined carefully for cracks or dents.",
            "Cracks or dents are carefully examined on the casing.",
            id="inspection-target-swapped",
        ),
        pytest.param(
            "Stable pressure is essential for safe filtration.",
            "For safe filtration, stable pressure is essential.",
            "Safe filtration is essential for stable pressure.",
            id="prerequisite-direction",
        ),
        pytest.param(
            "For safe filtration, stable pressure is essential.",
            "Stable pressure is essential for safe filtration.",
            "For stable pressure, safe filtration is essential.",
            id="prerequisite-direction-fronted",
        ),
        pytest.param(
            "The final inspection is essential for ensuring the archive stays dry, which protects the prints.",
            "For the archive to stay dry and protect the prints, the final inspection is essential.",
            "Ensuring the archive stays dry, which protects the prints, is essential for the final inspection.",
            id="prerequisite-direction-relative-clause",
        ),
        pytest.param(
            "The technician checks the opening for proper installation of the filter housing.",
            "For proper installation of the filter housing, the technician checks the opening.",
            "The technician checks the opening for proper installation on the filter housing.",
            id="installation-patient-becomes-site",
        ),
        pytest.param(
            "The mechanic verifies the brackets for correct installation on the support frame.",
            "For correct installation on the support frame, the mechanic verifies the brackets.",
            "The mechanic verifies the brackets for correct installation of the support frame.",
            id="installation-site-becomes-patient",
        ),
        pytest.param(
            "Every worker must record the receipt before closing the archive.",
            "Each worker must record the receipt before closing the archive.",
            "Each employee must record the receipt before closing the archive.",
            id="worker-group-narrowed",
        ),
        pytest.param(
            "Any issues are documented and reported to the maintenance team for repair.",
            "Any issues are both recorded and reported to the maintenance team for repair.",
            "The maintenance team receives reports of any issues for repair.",
            id="documentation-dropped-from-reporting",
        ),
        pytest.param(
            "During the check, Dana and Inspector Ellis noticed a vibration near the motor.",
            "A vibration occurred near the motor, and Dana and Inspector Ellis spotted it.",
            "During the check, Dana and Inspector Ellis noted the readings. A vibration occurred near the motor.",
            id="observation-replaced-by-occurrence",
        ),
        pytest.param(
            "Rita, after sorting the brass fasteners, returned to the workbench.",
            "After classifying the brass fasteners, Rita went back to the workbench.",
            "After collecting the brass fasteners, Rita went back to the workbench.",
            id="sorting-replaced-by-collection",
        ),
        pytest.param(
            "When borrowing a cable reel, the borrower must ensure the reel is in good condition.",
            "While borrowing a cable reel, the borrower must verify that the reel is in good condition.",
            "Before borrowing a cable reel, the borrower must verify that the reel is in good condition.",
            id="check-moved-before-event",
        ),
        pytest.param(
            "The east shelf held 14 kilograms of paper, whereas the west shelf held 11.",
            "The east shelf carried 14 kilograms of paper, while 11 kilograms sat on the west shelf.",
            "The east shelf carried 14 kilograms of paper, while 11 grams sat on the west shelf.",
            id="parallel-load-with-implied-unit",
        ),
        pytest.param(
            "The observatory received a reading that requires immediate attention.",
            "The observatory received a reading requiring immediate attention.",
            "The observatory received a reading that drew immediate attention.",
            id="requirement-participle",
        ),
        pytest.param(
            "For instance, an annual audit might be conducted each July.",
            "For example, a yearly audit may take place every July.",
            "For example, a yearly check happens every July.",
            id="recurring-event-possibility",
        ),
    ],
)
def test_document_rewriter_preserves_fact_bindings(endpoint, tmp_path, entry, original, equivalent, changed):
    from click.testing import CliRunner

    from remove_ai_watermarks.cli import main

    original += "\r\n"
    source, output = tmp_path / "source.txt", tmp_path / "output.txt"
    source.write_bytes(original.encode())
    output.write_bytes(b"existing")

    def execute(draft):
        endpoint.body = completion(json.dumps([draft]))
        if entry == "api":
            rewrite, _ = api.build_text_api_document_rewriters(
                base_url=endpoint.url, model="local-test", rewrite_style="standard", structured_output=True
            )
            lib.remove_text_invisible(
                source, output, document_rewriter=rewrite, document_validator=lib.verify_text_rewrite_facts
            )
            return 0
        stage = ["all", "--invisible"] if entry == "all" else ["invisible"]
        result = CliRunner().invoke(
            main,
            [
                "text",
                *stage,
                str(source),
                "-o",
                str(output),
                "--rewrite-spans",
                "--rewriter-backend",
                "ollama",
                "--ollama-url",
                endpoint.url,
                "--rewriter-model",
                "local-test",
            ],
        )
        return result.exit_code

    if entry == "api":
        with pytest.raises(RuntimeError, match="document_validator"):
            execute(changed)
    else:
        assert execute(changed) == 1
    assert output.read_bytes() == b"existing"
    assert execute(equivalent) == 0
    assert output.read_bytes() == (equivalent + "\r\n").encode()
    assert source.read_bytes() == original.encode()


def test_asserted_outcome_stays_valid_when_purpose_is_stated_too():
    original = "The process ensures compliance with safety standards by applying a check."
    repeated = (
        "To ensure compliance with safety standards, the process applies a check "
        "and ensures compliance with safety standards."
    )
    assert lib.verify_text_rewrite_facts(original, repeated)
    assert lib.verify_text_rewrite_facts(repeated, original)


@pytest.mark.parametrize("entry", ["api", "invisible", "all"])
def test_strict_span_first_draft_uses_aligned_sentence_repairs(endpoint, tmp_path, entry):
    from click.testing import CliRunner

    from remove_ai_watermarks.cli import main

    first = "The assistant labels the lenses."
    second = "The technician fits each lens on the patient's eye, adjusting for perfect vision."
    second_rewritten = "The technician places each lens on the patient's eye, adjusting to achieve flawless vision."
    original = f"# Clinic\r\n\r\n{first}\t{second}\r\n".encode()
    repaired = (
        b"# Clinic\r\n\r\nThe assistant marks the lenses.\t"
        b"The technician places each lens on the patient's eye, adjusting to achieve flawless vision.\r\n"
    )
    source, output = tmp_path / "source.md", tmp_path / "output.md"
    source.write_bytes(original)
    output.write_bytes(b"existing")

    def execute():
        if entry == "api":
            callbacks = api.build_text_api_strict_residual_rewriter(
                base_url=endpoint.url, model="local-test", initial_rewrite_style="standard"
            )
            return lib.remove_text_invisible(source, output, **callbacks).cleaned_text.encode()
        args = [
            "text",
            entry,
            str(source),
            "-o",
            str(output),
            "--strict-residual",
            "--rewrite-spans",
            "--rewriter-backend",
            "ollama",
            "--rewriter-model",
            "local-test",
            "--ollama-url",
            endpoint.url,
        ]
        if entry == "all":
            args.append("--invisible")
        result = CliRunner().invoke(main, args)
        if result.exit_code:
            raise RuntimeError(result.output)
        return output.read_bytes()

    endpoint.body = completion(json.dumps(["The assistant marks the lenses before the fitting begins."]))
    with pytest.raises(RuntimeError, match="changed a sentence boundary"):
        execute()
    assert output.read_bytes() == b"existing"
    assert len(endpoint.requests) == 1

    endpoint.body = completion(
        json.dumps(
            [
                "\"The assistant marks the lenses. The technician places each lens on the patient's eye, "
                'changing the angle to achieve flawless vision."',
            ]
        )
    )
    assert execute() == repaired
    assert source.read_bytes() == original
    assert output.read_bytes() == repaired
    assert len(endpoint.requests) == 2
    assert all(
        json.loads(call["payload"]["messages"][-1]["content"])["original"] == [f"{first}\t{second}"]
        for call in endpoint.requests
    )

    def respond(payload):
        query = json.loads(payload["messages"][-1]["content"])["original"]
        if payload["seed"] == 0:
            assert query == [f"{first}\t{second}"]
            return completion(json.dumps([f"{first} {second_rewritten}"]))
        assert query == [first]
        return completion('["The assistant marks the lenses."]')

    endpoint.body = respond
    assert execute() == repaired
    assert len(endpoint.requests) == 4


def test_cli_local_ollama_refuses_nonlocal_endpoint_and_fact_changes(endpoint, tmp_path):
    from click.testing import CliRunner

    from remove_ai_watermarks.cli import main

    source = tmp_path / "article.txt"
    output = tmp_path / "result.txt"
    source.write_text("Readers borrowed 12 books.")
    output.write_bytes(b"existing")
    command = [
        "text",
        "invisible",
        str(source),
        "-o",
        str(output),
        "--rewriter-backend",
        "ollama",
        "--rewriter-model",
        "local-test",
        "--ollama-url",
    ]
    runner = CliRunner()
    nonlocal_result = runner.invoke(main, [*command, "http://example.com/v1"])
    assert nonlocal_result.exit_code == 2
    assert "loopback" in nonlocal_result.output
    assert not endpoint.requests
    endpoint.body = completion('["Readers checked out 19 books."]')
    result = runner.invoke(main, [*command, endpoint.url])
    assert result.exit_code == 1
    assert "document_validator" in result.output
    assert len(endpoint.requests) == 1
    assert output.read_bytes() == b"existing"

    source.write_text("This action ensures that the control room remains safe and accessible.")
    endpoint.body = completion('["This step makes the control room safer and more accessible."]')
    result = runner.invoke(main, [*command, endpoint.url])
    assert result.exit_code == 1
    assert "document_validator" in result.output
    assert len(endpoint.requests) == 2
    assert output.read_bytes() == b"existing"

    source.write_text("If the pump is powered, the operator must unplug it.")
    endpoint.body = completion('["When the pump shows signs of power, the operator must unplug it."]')
    result = runner.invoke(main, [*command, endpoint.url])
    assert result.exit_code == 1
    assert "document_validator" in result.output
    assert len(endpoint.requests) == 3
    assert output.read_bytes() == b"existing"


def test_cli_keeps_output_when_rewrite_strengthens_a_contribution(endpoint: Endpoint, tmp_path: Path) -> None:
    from click.testing import CliRunner

    from remove_ai_watermarks.cli import main

    source = tmp_path / "source.txt"
    source.write_bytes(b"The added filter helps reduce noise.\r\n")
    output = tmp_path / "result.txt"
    output.write_bytes(b"previous result\r\n")
    endpoint.body = completion('["Noise is reduced by the added filter."]')

    result = CliRunner().invoke(
        main,
        [
            "text",
            "invisible",
            str(source),
            "-o",
            str(output),
            "--rewriter-backend",
            "ollama",
            "--rewriter-model",
            "local-test",
            "--ollama-url",
            endpoint.url,
        ],
    )

    assert result.exit_code == 1, result.output
    assert "document_validator" in result.output
    assert len(endpoint.requests) == 1
    assert output.read_bytes() == b"previous result\r\n"


def test_cli_local_ollama_retains_unchanged_spans_only_on_request(endpoint, tmp_path):
    from click.testing import CliRunner

    from remove_ai_watermarks.cli import main

    source = tmp_path / "article.txt"
    output = tmp_path / "result.txt"
    source.write_text("Readers visit the library.\n\nIt closes at noon.")
    endpoint.body = completion('["People visit the library.", "It closes at noon."]')
    command = [
        "text",
        "invisible",
        str(source),
        "-o",
        str(output),
        "--rewriter-backend",
        "ollama",
        "--rewriter-model",
        "local-test",
        "--ollama-url",
        endpoint.url,
    ]
    runner = CliRunner()
    strict = runner.invoke(main, command)
    assert strict.exit_code == 1
    assert not output.exists()
    partial = runner.invoke(main, [*command, "--allow-partial"])
    assert partial.exit_code == 0, partial.output
    assert "PARTIAL" in partial.output
    assert output.read_text() == "People visit the library.\n\nIt closes at noon."


@pytest.mark.parametrize(
    ("setting", "value"),
    [("temperature", True), ("temperature", float("nan")), ("temperature", -0.1), ("seed", True), ("seed", 1.5)],
)
def test_document_api_rejects_invalid_sampling_settings(endpoint, setting, value):
    with pytest.raises(ValueError, match=setting):
        api.build_text_api_document_rewriters(base_url=endpoint.url, model="test-model", **{setting: value})
    assert not endpoint.requests


def test_semantic_validator_checks_schema_and_verdict(endpoint):
    recorded: list[tuple[str, str, bool, str]] = []
    replies = iter(
        [
            completion(json.dumps({"faithful": False, "reason": "Changed 'cold' to 'expressionless'."})),
            completion(json.dumps({"faithful": True, "reason": "All facts preserved."})),
            completion(json.dumps({"faithful": "yes", "reason": "bad type"})),
        ]
    )
    endpoint.body = lambda _payload: next(replies)
    validator = api.build_text_api_semantic_validator(
        base_url=endpoint.url,
        model="verifier-model",
        on_verdict=lambda s, c, ok, r: recorded.append((s, c, ok, r)),
    )
    assert validator("Her expression was cold.", "Her face was expressionless.") is False
    assert validator("Her expression was cold.", "She wore a cold look.") is True
    with pytest.raises(RuntimeError, match="invalid verdict object"):
        validator("a", "b")
    assert len(recorded) == 2
    assert recorded[0][2:] == (False, "Changed 'cold' to 'expressionless'.")
    assert recorded[1][2:] == (True, "All facts preserved.")
    first_req = endpoint.requests[0]["payload"]
    assert first_req["model"] == "verifier-model"
    assert first_req["response_format"]["json_schema"]["schema"]["type"] == "object"


def test_verified_rewriter_repairs_with_verifier_reason_and_passes_cli(endpoint, tmp_path, monkeypatch):
    from click.testing import CliRunner

    from remove_ai_watermarks.cli import main

    monkeypatch.setenv("TEST_TEXT_API_KEY", "secret-token-xyz")
    source = tmp_path / "note.txt"
    source.write_text("Her expression was cold as the glue dried.")
    output = tmp_path / "clean.txt"
    replies = iter(
        [
            completion(json.dumps({"slots": ["Her face was expressionless when the glue had dried."]})),
            completion(json.dumps({"faithful": False, "reason": "Changed cold expression and timing."})),
            completion(json.dumps({"slots": ["While the glue dried, she kept a cold look."]})),
            completion(json.dumps({"faithful": True, "reason": "All facts and timing preserved."})),
        ]
    )
    endpoint.body = lambda _payload: next(replies)
    runner = CliRunner()
    res = runner.invoke(
        main,
        [
            "text",
            "invisible",
            str(source),
            "-o",
            str(output),
            "--rewriter-backend",
            "api",
            "--rewriter-model",
            "rewriter-model",
            "--verifier-model",
            "verifier-model",
            "--api-url",
            endpoint.url,
            "--api-key-env",
            "TEST_TEXT_API_KEY",
            "--api-timeout",
            "30",
        ],
    )
    assert res.exit_code == 0, res.output
    assert output.read_text() == "While the glue dried, she kept a cold look."
    assert [req["payload"]["model"] for req in endpoint.requests] == [
        "rewriter-model",
        "verifier-model",
        "rewriter-model",
        "verifier-model",
    ]
    repair_user = json.loads(endpoint.requests[2]["payload"]["messages"][1]["content"])
    assert repair_user["rejection_reason"] == "Changed cold expression and timing."
    assert endpoint.requests[0]["headers"]["Authorization"] == "Bearer secret-token-xyz"


def test_verified_rewriter_refuses_when_repair_also_fails(endpoint, tmp_path):
    source = tmp_path / "note.txt"
    source.write_text("Her expression was cold.")
    output = tmp_path / "clean.txt"
    replies = iter(
        [
            completion(json.dumps({"slots": ["Her face was neutral."]})),
            completion(json.dumps({"faithful": False, "reason": "Softened cold to neutral."})),
            completion(json.dumps({"slots": ["Her face showed no emotion."]})),
            completion(json.dumps({"faithful": False, "reason": "Still neutral instead of cold."})),
        ]
    )
    endpoint.body = lambda _payload: next(replies)
    callbacks = api.build_text_api_verified_rewriter(base_url=endpoint.url, model="rewriter-model")
    with pytest.raises(RuntimeError, match="document_validator"):
        lib.remove_text_invisible(source, output, **callbacks)
    assert not output.exists()


@pytest.mark.parametrize(
    ("extra_args", "error_fragment"),
    [
        (["--api-url", "https://example.invalid/v1"], "--api-url requires --rewriter-backend api"),
        (["--api-key-env", "OPENROUTER_API_KEY"], "--api-key-env requires --rewriter-backend api"),
        (["--api-timeout", "30"], "--api-timeout requires --rewriter-backend api"),
        (["--verifier-model", "qwen/qwen4-max"], "--verifier-model requires --rewriter-backend api"),
        (
            ["--rewriter-backend", "api", "--api-url", "https://example.invalid/v1"],
            "requires an explicit --rewriter-model",
        ),
        (["--rewriter-backend", "api", "--rewriter-model", "qwen/qwen4-max"], "requires an explicit --api-url"),
        (
            [
                "--rewriter-backend",
                "api",
                "--rewriter-model",
                "qwen/qwen4-max",
                "--api-url",
                "https://example.invalid/v1",
                "--api-key-env",
                "UNSET_RAIW_TEST_KEY",
            ],
            "UNSET_RAIW_TEST_KEY",
        ),
    ],
)
def test_cli_api_backend_option_validation(endpoint, tmp_path, monkeypatch, extra_args, error_fragment):
    from click.testing import CliRunner

    from remove_ai_watermarks.cli import main

    monkeypatch.delenv("UNSET_RAIW_TEST_KEY", raising=False)
    source = tmp_path / "note.txt"
    source.write_text("One simple sentence.")
    runner = CliRunner()
    res = runner.invoke(main, ["text", "invisible", str(source), *extra_args])
    assert res.exit_code == 2, res.output
    assert error_fragment in res.output
    assert not endpoint.requests


def test_chat_completion_client_validates_and_sends_top_p(endpoint):
    endpoint.body = completion("Guests used the room.")
    client = api.build_chat_completion_client(
        base_url=endpoint.url, model="test-model", temperature=1.0, top_p=0.95, seed=7
    )
    assert client([{"role": "user", "content": "Visitors used the room."}]) == "Guests used the room."
    payload = endpoint.requests[0]["payload"]
    assert payload["temperature"] == 1.0
    assert payload["top_p"] == 0.95
    assert payload["seed"] == 7
    with pytest.raises(ValueError, match="top_p"):
        api.build_chat_completion_client(base_url=endpoint.url, model="test-model", top_p=0.0)


def test_build_text_api_rewriter_uses_native_raiw_mode_for_raiw_models(endpoint):
    endpoint.body = completion("Guests stayed in the hall for 3 hours.")
    rewrite = api.build_text_api_rewriter(base_url=endpoint.url, model="wiltodelta/ai-text-humanizer", seed=42)
    assert getattr(rewrite, "_raiw_native", False) is True
    out = rewrite("Visitors stayed in the room for 3 hours.")
    assert out == "Guests stayed in the hall for 3 hours."
    payload = endpoint.requests[0]["payload"]
    assert payload["temperature"] == 1.0
    assert payload["top_p"] == 0.95
    assert payload["seed"] == 42
    assert len(payload["messages"]) == 1
    assert payload["messages"][0]["role"] == "user"
    assert "[[RAIW_SPAN_" not in payload["messages"][0]["content"]


def test_cli_api_and_ollama_route_raiw_models_to_native_rewriter(endpoint, tmp_path):
    from click.testing import CliRunner

    from remove_ai_watermarks.cli import main

    source = tmp_path / "draft.txt"
    source.write_text("First paragraph stays clear.\n\nSecond paragraph stays clear.", encoding="utf-8", newline="\n")
    endpoint.body = completion("Opening paragraph reads cleanly.\n\nClosing paragraph reads cleanly.")
    runner = CliRunner()
    res = runner.invoke(
        main,
        [
            "text",
            "invisible",
            str(source),
            "--rewriter-backend",
            "api",
            "--rewriter-model",
            "wiltodelta/raiw-text-rewriter-12b",
            "--api-url",
            endpoint.url,
        ],
    )
    assert res.exit_code == 0, res.output
    payload = endpoint.requests[0]["payload"]
    assert payload["temperature"] == 1.0
    assert payload["top_p"] == 0.95
    assert len(payload["messages"]) == 1
    assert "First paragraph stays clear.\n\nSecond paragraph stays clear." in payload["messages"][0]["content"]
