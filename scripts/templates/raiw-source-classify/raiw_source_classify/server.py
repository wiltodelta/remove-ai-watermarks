"""Minimal stdlib HTTP microservice for ``raiw-source-classify`` (zero web-framework dependencies)."""

from __future__ import annotations

import argparse
import email.parser
import email.policy
import json
import logging
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlsplit

from raiw_source_classify import (
    ALL_PROVIDER_CLASSES,
    MODEL_FILE,
    MODEL_SCHEMA,
    SourceClassifier,
    resolve_weights_path,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

log = logging.getLogger(__name__)

DEFAULT_MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def _extract_image_bytes(content_type: str, body: bytes) -> bytes:
    """Extract raw image bytes from either a multipart/form-data upload or raw binary POST body."""
    if not body:
        raise ValueError("empty request body")
    if content_type.lower().startswith("multipart/form-data"):
        header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
        message = email.parser.BytesParser(policy=email.policy.default).parsebytes(header + body)
        for part in message.iter_parts():
            payload = part.get_payload(decode=True)
            if payload:
                return bytes(payload)
        raise ValueError("multipart request contained no file part")
    return body


def create_server(
    host: str,
    port: int,
    *,
    weights_path: Path | None = None,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> ThreadingHTTPServer:
    """Create a threaded HTTP server exposing ``GET /health`` and ``POST /classify``."""
    classifier = SourceClassifier(weights_path=weights_path)

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            log.info("%s - %s", self.address_string(), format % args)

        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            encoded = (json.dumps(payload) + "\n").encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            if self.path.split("?", 1)[0] != "/health":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "schema": MODEL_SCHEMA,
                    "artifact_file": MODEL_FILE,
                    "providers": list(ALL_PROVIDER_CLASSES),
                    "watermark_truth": "unknown",
                },
            )

        def do_POST(self) -> None:
            parsed = urlsplit(self.path)
            if parsed.path != "/classify":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            qs = parse_qs(parsed.query)
            want_heatmap = any(v.lower() in {"1", "true", "yes"} for v in qs.get("heatmap", ()))
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid Content-Length"})
                return
            if content_length <= 0:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "empty request body"})
                return
            if content_length > max_upload_bytes:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"error": f"payload exceeds {max_upload_bytes} bytes"},
                )
                return
            body = self.rfile.read(content_length)
            content_type = self.headers.get("Content-Type", "application/octet-stream")
            try:
                image_bytes = _extract_image_bytes(content_type, body)
                result = classifier.classify(image_bytes, return_heatmap=want_heatmap)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            except Exception as exc:
                log.warning("Classification failed: %s", exc)
                self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, result.to_dict())

    return ThreadingHTTPServer((host, port), _Handler)


def main(argv: Sequence[str] | None = None) -> int:
    """Start the standalone HTTP classification server."""
    parser = argparse.ArgumentParser(
        prog="raiw-source-classify-server",
        description="HTTP microservice for raiw-source-classify (GET /health, POST /classify).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    parser.add_argument("--weights", type=Path, default=None, help="Optional local .npz weights path.")
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Download and verify the model weights before accepting HTTP requests.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    max_bytes = int(os.environ.get("RAIW_MAX_UPLOAD_BYTES", str(DEFAULT_MAX_UPLOAD_BYTES)))
    if args.preload:
        resolved = resolve_weights_path(args.weights)
        log.info("Preloaded verified weights from %s", resolved)

    server = create_server(args.host, args.port, weights_path=args.weights, max_upload_bytes=max_bytes)
    log.info("Listening on http://%s:%d (POST /classify, GET /health)", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
