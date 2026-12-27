"""Local image endpoint for the n8n example."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from flask import Flask, Response, abort, request, send_file
from PIL import Image

from remove_ai_watermarks import remove_all, remove_visible

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024


@app.post("/clean")
def clean() -> Response:
    """Return a separate file in the original format without trusting the upload name."""
    upload = request.files["file"]
    try:
        with Image.open(upload.stream, formats=("PNG", "JPEG")) as image:
            if image.width * image.height > 12_000_000 or getattr(image, "is_animated", False):
                abort(422)
            suffix = ".png" if image.format == "PNG" else ".jpg"
            image.verify()
    except (OSError, SyntaxError, Image.DecompressionBombError):
        abort(422)

    with TemporaryDirectory() as directory:
        source = Path(directory) / ("input" + suffix)
        output = Path(directory) / ("processed" + suffix)
        upload.stream.seek(0)
        upload.save(source)
        mode = request.form.get("mode", "visible")
        if mode == "visible":
            remove_visible(source, output, backend="cv2", strip_metadata=True)
        elif mode == "all":
            try:
                import torch
            except ImportError:
                abort(503)
            if not torch.cuda.is_available() or remove_all(source, output, backend="cv2").invisible == "unavailable":
                abort(503)
        else:
            abort(400)
        return send_file(BytesIO(output.read_bytes()), download_name=output.name, as_attachment=True)
