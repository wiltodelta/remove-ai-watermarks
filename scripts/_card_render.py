"""Shared headless-Chrome HTML-to-PNG card renderer for RAIW release cards."""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, PngImagePlugin

_CHROME_CANDIDATES: tuple[str, ...] = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "google-chrome",
    "chromium",
    "chromium-browser",
)

_FONT_MIME_BY_SUFFIX: dict[str, tuple[str, str]] = {
    ".woff2": ("font/woff2", "woff2"),
    ".ttf": ("font/ttf", "truetype"),
}


def local_font_css() -> str:
    """Inline bundled SIL OFL portfolio fonts when present on the local workstation."""
    home = Path.home()
    fonts_dir = Path(
        os.environ.get(
            "RAIW_CARD_FONTS_DIR",
            str(home / "Documents" / "GitHub" / "wiltodelta-app" / "public" / "fonts"),
        )
    )
    mono = home / "Library" / "Fonts" / "JetBrainsMono-Medium.ttf"
    entries = (
        ("Alegreya", "400 900", "normal", fonts_dir / "alegreya-latin-wght-normal.woff2"),
        ("Alegreya", "400 900", "italic", fonts_dir / "alegreya-latin-wght-italic.woff2"),
        ("Alegreya Sans", "400", "normal", fonts_dir / "alegreya-sans-latin-400-normal.woff2"),
        ("Alegreya Sans", "500", "normal", fonts_dir / "alegreya-sans-latin-500-normal.woff2"),
        ("JetBrains Mono", "500", "normal", mono),
    )
    blocks: list[str] = []
    for family, weight, style, path in entries:
        if not path.is_file():
            continue
        mime, fmt = _FONT_MIME_BY_SUFFIX[path.suffix.lower()]
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        blocks.append(
            f"@font-face {{ font-family: '{family}'; font-weight: {weight}; font-style: {style}; "
            f"src: url('data:{mime};base64,{b64}') format('{fmt}'); }}"
        )
    return "\n".join(blocks)


def find_chrome(target_name: str) -> str:
    """Locate headless Chrome/Chromium, honoring ``CHROME_BIN`` when set."""
    env_chrome = os.environ.get("CHROME_BIN")
    if env_chrome and Path(env_chrome).is_file():
        return env_chrome
    for candidate in _CHROME_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    raise RuntimeError(f"Headless Chrome/Chromium is required to render {target_name}.")


def render_html_card_png(
    html_text: str,
    output_path: Path,
    metadata: dict[str, str],
    *,
    size: tuple[int, int] = (1600, 900),
    temp_prefix: str = "raiw-card-",
) -> None:
    """Render HTML via headless Chrome at 2x supersampling and save a LANCZOS-downscaled PNG.

    Capturing at ``--force-device-scale-factor=2`` and downsampling with Lanczos
    preserves crisp serif anti-aliasing and 1px keylines on dark surfaces.
    """
    chrome = find_chrome(output_path.name)
    width, height = size
    headless_flag = "--headless" if "headless-shell" in Path(chrome).name else "--headless=new"

    with tempfile.TemporaryDirectory(prefix=temp_prefix) as tmpdir:
        tmp = Path(tmpdir)
        html_file = tmp / "card.html"
        raw_png = tmp / "raw.png"
        html_file.write_text(html_text, encoding="utf-8")

        subprocess.run(  # noqa: S603
            [
                chrome,
                headless_flag,
                "--disable-gpu",
                "--hide-scrollbars",
                f"--user-data-dir={tmp / 'chrome-profile'}",
                f"--window-size={width},{height}",
                "--force-device-scale-factor=2",
                "--virtual-time-budget=2000",
                f"--screenshot={raw_png}",
                html_file.as_uri(),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        meta = PngImagePlugin.PngInfo()
        for key, value in metadata.items():
            meta.add_text(key, value)

        with Image.open(raw_png) as img:
            final_img = img.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            final_img.save(output_path, format="PNG", pnginfo=meta, optimize=True)
