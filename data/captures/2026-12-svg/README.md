# Provider SVG captures, December 2026

Original SVG outputs captured from the maintainer's own accounts on 2026-12-28
and cleared for publication by the maintainer. Every prompt is a neutral
minimalist coffee-mug poster (`COFFEE`).

Files are stored byte-for-byte as served so container provenance (C2PA Appendix
A.3.3 `<metadata><c2pa:manifest>`, embedded base64 raster C2PA manifests, and
XML namespace serialization) remains intact.

Services covered:

- `gemini-api`: direct Gemini API `models/gemini-nano-banana-3` with
  `imageConfig.task = "SVG_LAYERING"` (hybrid SVG carrying embedded RGBA PNG
  and RGB JPEG layers with valid Google LLC C2PA + SynthID provenance; Google's
  `gemini-web` SynthID verifier returned `detected` on the metadata-stripped
  foreground RGBA PNG and `indeterminate` on the low-detail beige backdrop JPEG).
- `higgsfield`: hosted `nano_banana_3` (`output_format="svg"`, re-serialized
  with `<ns0:svg>` and inlined TTF `@font-face` while preserving embedded
  Google LLC C2PA rasters), `recraft_v4_1` (`model_type="vector"`, carrying a
  valid signed C2PA Appendix A.3.3 `<metadata><c2pa:manifest>` from
  `recraft.ai`), `ideogram_vector` (`operation="generate"`, bare SVG), and
  `gpt_image_2_6` (`output_format="svg"`, bare SVG).
- `openai-api`: direct OpenAI Images API `gpt-image-2.6-flare`
  (`output_format="svg"`, `svg.model="gpt-6.1-terra"`, bare SVG) and Responses
  API `gpt-5.4-mini` Code Interpreter container file download (bare SVG).
- `claude-web`: `claude.ai` Sonnet 5.6 Artifact "Download as SVG", carrying a
  valid signed C2PA 2.4 Appendix A.3.3 `<metadata><c2pa:manifest>` at the end
  of the document (`Anthropic Files 1.0.0`, action
  `c2pa.opened, com.anthropic.claude.provided`, a neutral signer, not an
  AI-source claim).

Full forensic analysis and v0.94.7 gap verification live in
[`docs/svg-watermark-research.md`](../../../docs/svg-watermark-research.md).

- License: repository license; generated and explicitly cleared by the maintainer
