"""Local, lazy perceptual distance for fidelity-profile acceptance."""

# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PIL import Image

# SHA-256 of lpips==0.1.4's bundled weights/v0.1/alex.pth (five 1xCx1x1 linear layers).
_LPIPS_ALEX_V01_SHA256 = "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0"


def _load_alex_lpips() -> Any:
    """Load AlexNet LPIPS without triggering PyTorch 2.16+'s legacy-pickle failure."""
    import lpips
    import torch

    weights_path = Path(inspect.getfile(lpips.LPIPS)).parent / "weights" / "v0.1" / "alex.pth"
    digest = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    if digest != _LPIPS_ALEX_V01_SHA256:
        raise RuntimeError(f"Unexpected LPIPS AlexNet weights checksum: {digest}")
    model = lpips.LPIPS(net="alex", pretrained=False, verbose=False)
    # lpips 0.1.4 ships a legacy pre-zipfile .pth rejected under weights_only=True in PyTorch 2.16+.
    # The exact bundled artifact is digest-verified above before loading.
    state = torch.load(weights_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state, strict=False)
    return model.float().cpu().train(False)


class LocalPerceptualMetric:
    """Use the fixed AlexNet LPIPS model without loading it during construction."""

    def __init__(self) -> None:
        self._model: Any = None

    def __call__(self, reference: Image.Image, candidate: Image.Image) -> float:
        import numpy as np
        import torch
        from PIL import Image

        if self._model is None:
            self._model = _load_alex_lpips()
        reference = reference.convert("RGB")
        reference.thumbnail((1024, 1024))
        candidate = candidate.convert("RGB").resize(reference.size, Image.Resampling.LANCZOS)
        tensors = [
            torch.from_numpy(np.asarray(image, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1).unsqueeze(0)
            for image in (reference, candidate)
        ]
        with torch.inference_mode():
            return float(self._model(*tensors).item())
