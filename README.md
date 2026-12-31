# Remove AI Watermarks

[![PyPI](https://img.shields.io/pypi/v/remove-ai-watermarks?logo=pypi&logoColor=white)](https://pypi.org/project/remove-ai-watermarks/)
[![Python](https://img.shields.io/pypi/pyversions/remove-ai-watermarks?logo=python&logoColor=white)](https://pypi.org/project/remove-ai-watermarks/)
[![Downloads](https://static.pepy.tech/badge/remove-ai-watermarks/month)](https://pepy.tech/project/remove-ai-watermarks)
[![License](https://img.shields.io/pypi/l/remove-ai-watermarks?color=blue)](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/LICENSE)
[![Tests](https://github.com/wiltodelta/remove-ai-watermarks/actions/workflows/test.yml/badge.svg)](https://github.com/wiltodelta/remove-ai-watermarks/actions/workflows/test.yml)
[![Sponsor](https://img.shields.io/badge/Sponsor-GitHub-db61a2?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/wiltodelta)
[![skills.sh](https://skills.sh/b/wiltodelta/remove-ai-watermarks)](https://skills.sh/b/wiltodelta/remove-ai-watermarks)
[![Glama MCP server](https://glama.ai/mcp/servers/wiltodelta/remove-ai-watermarks/badges/score.svg)](https://glama.ai/mcp/servers/wiltodelta/remove-ai-watermarks)

By [Victor Kuznetsov](https://wiltodelta.com/) · [project page](https://wiltodelta.com/projects/remove-ai-watermarks/) · hosted at [raiw.cc](https://raiw.cc).

Open-source Apache-2.0 CLI, Python library, MCP server, and agent skill to inspect provenance, strip AI metadata, and remove visible and invisible AI watermarks across **images, video, audio, text, and SVG** -- locally on content you generated or edited.

- **All five media types in one tool**: images (`PNG`, `JPG`, `WebP`, `HEIC`, `AVIF`, `GIF`, `TIFF`, `JXL`), video (`MP4`, `MOV`, `M4V`, `MKV`, `WebM`, `AVI`, `FLV` with native resolution, VFR, and 10-bit HEVC/HDR), audio (`WAV`, `FLAC`, `MP3`, `M4A`, `OGG`, `Opus`, `AAC`, `MKA` with 5.1/7.1 surround), text (`MD`, `HTML`, `TXT`), and hybrid **SVG** (C2PA Appendix A.3.3, XMP/IPTC/TC260, and embedded-raster pixel cleaning).
- **Lossless where possible, fail-closed everywhere**: JPEG DCT scans, PNG/GIF/WebP pixels, and video/audio streams stay intact during metadata stripping; outputs publish atomically only after verification passes; missing signals report `unknown`, never a fake "clean" claim.
- **100% local and privacy-first**: zero silent uploads, bundled offline FFmpeg in `[video]`, and Apple Silicon MPS support for 3D `Wan 2.1` video and MLX 4-bit text rewriting.
- **Works in your workflow**: CLI (`uv`, `pipx`, `pip`, **Homebrew**), Python API, **MCP server**, **Agent Skill** (Claude Code, Codex, Cursor, Gemini CLI), **ComfyUI nodes**, [n8n workflow](https://github.com/wiltodelta/remove-ai-watermarks/tree/main/examples/n8n), and live [Hugging Face Spaces](https://huggingface.co/spaces/wiltodelta/remove-ai-watermarks).

| Before | After |
| --- | --- |
| ![Image with a visible Gemini watermark](https://raw.githubusercontent.com/wiltodelta/remove-ai-watermarks/main/demo_banana_before.png) | ![Image after visible watermark removal](https://raw.githubusercontent.com/wiltodelta/remove-ai-watermarks/main/demo_banana_after.png) |

```bash
# Install with uv, Homebrew, or pip
uv tool install "remove-ai-watermarks[visible]"
# or: brew install wiltodelta/tap/remove-ai-watermarks

# Inspect without modifying, or clean in one command
remove-ai-watermarks identify image.png
remove-ai-watermarks all image.png -o clean.png
```

> **No GPU or prefer not to install?** [raiw.cc](https://raiw.cc) runs this library as a hosted service with the GPU included. Visible mark and metadata removal up to 12 MP are free there; original resolution above 12 MP and invisible watermark removal are paid. A hosted [REST API with OpenAPI 3.1 docs](https://raiw.cc/api) for images, video, audio, and text is also available. [Project page](https://wiltodelta.com/projects/raiw/) · by [Victor Kuznetsov](https://wiltodelta.com/).

> **Standalone open-weight models (Apache-2.0, usable without this library):**
>
> | Model | Key capability | Quick start | Links |
> | --- | --- | --- | --- |
> | **AI Image Detector & 10-Provider Classifier** (`61 MB` CPU ONNX, no PyTorch) | Open-set 10-provider + version attribution, `0.0%` FPR on 200 non-AI traps (screenshots, diagrams, scans, camera photos) | `pip install raiw-source-classify` | [GitHub](https://github.com/wiltodelta/raiw-source-classify) · [HF Model](https://huggingface.co/wiltodelta/raiw-source-classify) · [CPU Demo](https://huggingface.co/spaces/wiltodelta/ai-image-detector) · [20-Detector Leaderboard](https://huggingface.co/spaces/wiltodelta/ai-image-detector-leaderboard) · [578-Image Dataset](https://huggingface.co/datasets/wiltodelta/ai-image-detector-false-positives-bench) · [Replicate](https://replicate.com/wiltodelta/ai-image-detector) |
> | **AI Text Humanizer** (`Gemma-4-12B` & compact `E4B`, 9 languages) | 1-shot factual prose rewriter preserving numbers, dates, and Markdown lists (`0.991` Non-EN NLI, `18/18` API exact numbers) | `ollama run wiltodelta/ai-text-humanizer` | [Ollama](https://ollama.com/wiltodelta/ai-text-humanizer) · [GitHub](https://github.com/wiltodelta/ai-text-humanizer) · [HF GGUF](https://huggingface.co/wiltodelta/ai-text-humanizer) · [ZeroGPU Demo](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer) · [Leaderboard](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer-leaderboard) · [Benchmark Dataset](https://huggingface.co/datasets/wiltodelta/ai-text-humanizer-bench) |

> This is a research project on AI provenance signals, for lawful use on content
> you own. It is provided as is, without warranty or liability, and each user is
> responsible for how they use it. It does not target stock agency previews or
> other watermarks that protect third party paid content. Some jurisdictions,
> including China, restrict removing AI labels or supplying tools that do. See
> [scope, safety, and legal notes](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/legal-and-safety.md).

## Try a read-only check

Use Python 3.11 through 3.14 in a fresh virtual environment and an empty directory.
The base package includes Pillow. This example creates a blank PNG with a sample
generation tag, then reads it back.

```bash
python -m pip install remove-ai-watermarks
python -c "from PIL import Image, PngImagePlugin
info = PngImagePlugin.PngInfo()
info.add_text('parameters', 'Steps: 20, Sampler: Euler')
Image.new('RGB', (64, 64)).save('sample.png', pnginfo=info)"
remove-ai-watermarks identify sample.png
```

Look for `Embedded generation parameters`. The verdict comes from the tag we
added. Run `remove-ai-watermarks identify image.png` on your own file next.
An unknown origin means the installed checks found no conclusive signal.

| Task | Package | Hardware or tools |
| --- | --- | --- |
| Read or strip image/SVG/text metadata | `remove-ai-watermarks` | CPU |
| Detect or remove visible image/SVG labels | `remove-ai-watermarks[visible]` | CPU |
| Process visible video labels | `remove-ai-watermarks[video]` | CPU, bundled FFmpeg on supported platforms |
| Check compatible AudioSeal marks | `remove-ai-watermarks[audio-detect]` | ffmpeg and ffprobe |
| Regenerate images to remove invisible marks | `remove-ai-watermarks[qwen-zimage]` | NVIDIA GPU with CUDA |

See [installation modes](https://github.com/wiltodelta/remove-ai-watermarks#installation-modes) for other detectors and model requirements, or [install the agent skill](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/agent-skill.md#install).

## Choose what you want to do

| Goal | Command | GPU |
| --- | --- | --- |
| Find provenance signals and watermarks | `identify` | No |
| Classify likely AI provider and model version from pixels (opt-in, not provenance) | `classify-source` | No |
| Remove known visible AI marks | `visible` | No |
| Erase a region you select | `erase` | No |
| Strip AI metadata | `metadata` | No |
| Identify supported video provenance | `video identify` | No |
| Inspect audio metadata and compatible public-model evidence | `audio identify` (`--scheme auto`, `audioseal`, `wavmark`, `perth`, `silentcipher`, or `all`) | No |
| Strip AI metadata from audio | `audio metadata` | No |
| Process a detected compatible audio watermark and verify the saved file (`.wav`, `.flac`, `.mp3`, `.m4a`, `.ogg`, `.oga`, `.opus`, `.aac`, `.mka`) | `audio invisible` | No |
| Strip AI metadata and optionally clean compatible audio watermarks | `audio all` / `audio batch` | No |
| Process all or selected audio tracks (`--stream`) while copying encoded video | `video audio` | No |
| Remove visible marks, AI metadata, and opt-in video/audio invisible marks | `video all` | Depends on `--invisible` |
| Strip AI metadata from video | `video metadata` | No |
| Remove a registered visible AI mark from video | `video visible` | No |
| Erase user-specified `(x, y, w, h)` regions across video frames | `video erase` / `erase` | No |
| Process a directory of videos | `video batch` | Depends on mode |
| Detect or disrupt public VideoSeal/PixelSeal/ChunkySeal video marks | `video message` (`detect` / `identify` / `remove`) | Optional |
| Regenerate video pixels (`--profile auto`, calibrated SynthID, Seedance, or `Wan 2.1` on CUDA/MPS) | `video invisible` | Recommended |
| Identify C2PA text/HTML/SVG wrappers, `VSRMark`, and Unicode steganography | `text identify` | No |
| Strip C2PA text/HTML/SVG wrappers, `VSRMark`, and Unicode steganography | `text metadata` | No |
| Regenerate unlocked prose for best-effort token-watermark removal | `text invisible` | Recommended |
| Strip text provenance and optionally regenerate prose spans | `text all` | Depends on `--invisible` |
| Regenerate an image to disrupt invisible watermarks | `invisible` | Required (CUDA) |
| Run visible, invisible, and metadata removal | `all` | Recommended |
| Process a directory | `batch` | Depends on mode |

Install `remove-ai-watermarks[text]` for the default local Transformers text
rewriter (`wiltodelta/raiw-text-rewriter-12b`) and its packaged language
checker. Local text regeneration also supports optional Apple silicon MLX
models through `remove-ai-watermarks[text-mlx]` and `--rewriter-backend mlx`
(defaulting to `wiltodelta/raiw-text-rewriter-12b-mlx-4bit`, overridable via
`--rewriter-model`). With `remove-ai-watermarks[text-api]`, the CLI also
connects to a locally served Ollama model (`--rewriter-backend ollama`) or an
explicit OpenAI-compatible Chat Completions endpoint (`--rewriter-backend api`),
alongside the
[Python API](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/python-api.md#optional-api-text-rewriter).
Review generated prose for factual fidelity.
See the [text CLI](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/cli.md#identify-and-clean-text).

Public VideoSeal, PixelSeal, and ChunkySeal video checks and processing
use [`video message`](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/cli.md#public-model-video-messages).
Known-message checks and processing require an independently known encoder
message; `video message detect` is a blind presence check. Neither certifies
arbitrary unknown marks or provider deployments.

Microsoft Paint and Photos InvisMark declarations are routed automatically to
pixel regeneration. The `all` command removes both the hidden pixel watermark and
its linked C2PA manifest; metadata stripping alone removes only the manifest. A
specialized Python API can inspect and disrupt the validated local
`Watermarker.dll` payload without diffusion.

## Installation modes

| Need | Install |
| --- | --- |
| Metadata inspection and stripping | `remove-ai-watermarks` |
| 10-provider source-export & model-version classification | `remove-ai-watermarks[source-classify]` |
| Visible detection and removal | `remove-ai-watermarks[visible]` |
| Visible video processing | `remove-ai-watermarks[video]` |
| Public VideoSeal/PixelSeal/ChunkySeal checks | `remove-ai-watermarks[video-detect]`, add `diffusion` for VAE |
| Video SynthID removal | `remove-ai-watermarks[video,diffusion]` |
| Audio sample processing and spectral disruption | `remove-ai-watermarks[audio]` |
| Compatible public audio watermark detection (AudioSeal) | `remove-ai-watermarks[audio-detect]` |
| Neural audio codec resynthesis (EnCodec / DAC / SNAC) | `remove-ai-watermarks[audio-codec]` |
| Torch-free DWT-DCT detection | `remove-ai-watermarks[detect]` |
| Direct local Paint InvisMark disruption | `remove-ai-watermarks[pixels]` |
| Invisible image removal (needs CUDA) | `remove-ai-watermarks[qwen-zimage]` |
| Production removal and default classifier backends | `remove-ai-watermarks[all]` |
| Optional OCR proposals for operator verification | `remove-ai-watermarks[text-draft]` |

Lower-level and specialized extras include `pixels`, `heif`, `trustmark`,
`migan`, `lama`, `diffusion`, `source-classify`,
`audio-wavmark`, `audio-perth`, and `audio-silentcipher`. The
[installation guide](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/installation.md#feature-extras) documents their exact
dependency composition, Python compatibility, and model requirements.

## Quick start

Install the metadata-focused default CLI:

```bash
uv tool install remove-ai-watermarks
```

Inspect an image:

```bash
remove-ai-watermarks identify image.png
```

For an abstaining, CPU-only 10-provider source-export and model-version
classifier from pixels after metadata removal (`classify_source` and CLI
`classify-source`), install `source-classify`. `identify` never runs it, and it
is not a SynthID detector:

```bash
uv tool install --force "remove-ai-watermarks[source-classify]"
remove-ai-watermarks classify-source image.png
```

```python
import remove_ai_watermarks as raiw

result = raiw.classify_source("image.png")
print(result.label, result.version_subfamily, result.synthetic_detected, result.confidence)
```

Guide: [source-pipeline classification](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/source-classify.md). Model card and weights: [`wiltodelta/raiw-source-classify` on Hugging Face](https://huggingface.co/wiltodelta/raiw-source-classify) and [GitHub](https://github.com/wiltodelta/raiw-source-classify).

Signed provenance is the supported route for SynthID and `identify` reads it.
There is no local SynthID pixel detector in the package. Research on a
periodic lattice expert is in `scripts/synthid_runtime/` and
[synthid-detector-research.md](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/synthid-detector-research.md).

For visible watermark removal, install the pixel dependencies:

```bash
uv tool install --force "remove-ai-watermarks[visible]"
```

Then remove a known visible mark and AI metadata:

```bash
remove-ai-watermarks visible image.png -o clean.png
```

Strip metadata without running visible inpainting or diffusion:

```bash
remove-ai-watermarks metadata image.png --remove -o clean.png
```

Without `-o` this command overwrites the source in place.

Inspect or remove AI metadata from an MP4, MOV, M4V, WebM, MKV, AVI, or FLV
file:

```bash
remove-ai-watermarks video metadata input.mp4 --check
remove-ai-watermarks video metadata input.mp4 --remove -o clean.mp4
```

The `video metadata` command does not transcode video or audio streams. Unlike
the image command above, when `-o` is omitted it writes `<source>_clean` and
preserves the original. MP4 and MOV
inspection includes the native TC260 `AIGC` tag in
`moov.udta.meta.keys/ilst`, including a `moov` placed after the media payload,
plus the QuickTime-form `meta` variants Doubao's iOS export writes (a bare
`meta` box as a direct `moov` child, and a keyless `hdlr=mdir` metadata list).
Keyed `workflow` and `prompt` entries in the same metadata-list structure are
also detected and removed, including ComfyUI exports.
MKV and WebM inspection reads the normative
`Segment.Tags.Tag.SimpleTag` placement. AVI uses `LIST/INFO/AIGC`, while FLV
uses `script.onMetaData.AIGC`. The non-ISOBMFF formats are remuxed with stream
copy for removal.

Use the product-oriented video path to identify or clean a file:

```bash
uv tool install --force "remove-ai-watermarks[video]"
remove-ai-watermarks video identify input.mp4
remove-ai-watermarks video all input.mp4 -o clean.mp4
```

`video identify` also names invisible watermark hints from metadata and provider
policy. These are separate from pixel detection and per-file removal verification.

`video all` removes a stable registered visible mark when present and always
strips verified AI metadata. If neither signal is found, it still writes a
same-container passthrough, so application callers get one predictable output
contract. Proprietary invisible-video removal is excluded by default:
`--invisible` opts into the lossy, oracle-certified video SynthID profile (preserving native resolution and frame rate with motion-compensated temporal stabilization by default, or routing to 3D `Wan 2.1` on BF16 CUDA or Apple Silicon MPS with `>= 16 GiB` RAM under `--profile auto`), and `--audio-invisible` inspects and cleans compatible watermarked audio tracks in the same atomic pipeline.

Process a directory with the same contract:

```bash
remove-ai-watermarks video batch ./videos --mode all
```

Remove a supported visible video mark:

```bash
remove-ai-watermarks video visible input.mp4 -o clean.mp4
remove-ai-watermarks video visible veo.mp4 --mark veo -o veo_clean.mp4
remove-ai-watermarks video visible seedance.mp4 --mark seedance -o seedance_clean.mp4
remove-ai-watermarks video visible dola.mp4 --mark dola -o dola_clean.mp4
remove-ai-watermarks video visible hailuo.mp4 --mark hailuo -o hailuo_clean.mp4
remove-ai-watermarks video visible kling.mp4 --mark kling -o kling_clean.mp4
```

For portrait exports with verified CapCut C2PA, the video path recognizes the
standalone `Ai` sparkle. With `--invisible --profile auto`, it also selects the
Seedance pixel profile for that export.

This path scans the complete sequence before changing pixels. It accepts only a
mark that repeats at a stable position across adjacent frames, then reuses the
same OpenCV, MI-GAN, or LaMa fill backends as image removal. Audio is copied
without re-encoding and is allowed to reach its natural end; the video stream
is transcoded because its pixels change. By default, a guarded optical-flow
pass motion-aligns the preceding accepted fill and blends it only when the
nearby source context agrees; use `--no-temporal-consistency` to disable it.
The encoder preserves supported 8-bit and 10-bit HDR (`yuv420p10le`, `bt2020nc`,
`smpte2084`/`arib-std-b67`) source chroma sampling, color tags, and MP4/MOV track timescale instead
of relying on ffmpeg's implicit raw-BGR defaults. Variable frame intervals are
preserved through a timestamped in-memory NUT bridge instead of being flattened
to the average frame rate. Non-zero source start timestamps are retained
together with the copied audio offset. The default `--mark auto`
scans all providers in one decode pass and selects the first stable match in
the specificity order shown below. Valid Google AI-video provenance breaks a
Sora/Veo cross-match in favor of Veo when the diamond is nested in the Sora
region or Veo persists through the complete clip while Sora does not.
Pass an explicit mark to restrict detection to one provider.
Sora covers the moving Sora 2 mascot, with or without the wordmark; mascot-only
matches also require the complete two-eye shape. Veo covers both the current
four-point diamond and the legacy `Veo` text. Seedance covers the fixed boxed
`AI` label, Dola covers the fixed `Dola AI` text, Hailuo AI covers the composite
`MINIMAX | hailuo AI` label, and Kling AI covers the bottom-right `KLING AI` or
`KlingAI` label with its version suffix. A completed encode is published
atomically. No output is written when no stable mark is found.
Unsupported pixel formats are rejected before encoding rather than silently
reduced to 8-bit SDR.

Apply the calibrated video-pixel SynthID-removal profile:

```bash
uv tool install --force "remove-ai-watermarks[video,diffusion]"
remove-ai-watermarks video invisible input.mp4 -o clean.mp4
```

This path regenerates the complete sequence while preserving native resolution
and frame rate (using 3D `Wan 2.1` on BF16 CUDA or `>= 16 GiB` Apple Silicon MPS,
or the calibrated 2D VAE guide otherwise), automatically cleans SynthID audio
tracks via 44.1 kHz DAC when `[video,diffusion]` is installed (pass
`--no-audio-invisible` to keep audio copied unchanged), strips source metadata,
and publishes the completed encode atomically. Google does not publish a local
decoder, so a fresh provider check remains useful for unusually important files
or after provider changes; the CLI reports regeneration rather than claiming a
per-file SynthID verdict.

For invisible watermark removal through the CLI or high-level API, install the
`qwen-zimage` extra. **An NVIDIA GPU is required**: all diffusion profiles are
CUDA-only, and there is no CPU or MPS fallback. The specialized local Paint API
uses the `pixels` extra without CUDA.

```bash
uv tool install --force "remove-ai-watermarks[qwen-zimage]"
remove-ai-watermarks invisible image.png -o clean.png
```

If the local detectors cannot confirm an invisible watermark but you know the
image came from an AI generator, add `--force`:

```bash
remove-ai-watermarks invisible image.png -o clean.png --force
```

Typography-heavy images can opt into the experimental verified-text post-pass
through the Python API (`InvisibleOptions(text_manifest=...)`). It accepts
manually reviewed strings and line boxes or an operator-verified geometry-only
manifest; it never treats raw OCR output as ground truth or runs automatically:

```bash
uv pip install "remove-ai-watermarks[text-restoration]"
```

See the [Python API guide](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/python-api.md#restore-operator-verified-text) for the manifest
schema, compatibility restrictions, and oracle caveats.

See the [installation guide](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/installation.md) for Homebrew, uv, optional
features, and development setup.

## Examples

### Visible Gemini mark

The `after` raster at the top of this page is generated from the tracked `before`
raster by the public path:

```bash
uv run remove-ai-watermarks visible demo_banana_before.png \
  --backend migan -o demo_banana_after.png
```

### High quality invisible removal

`qwen-zimage` is the default profile: a Qwen-Image-2512 Lightning pass under Canny
ControlNet, followed by SAM-masked Z-Image repair of any detected face. The
alternative, `sdxl-zimage`, swaps the global stage for SDXL and keeps the same face
stage. `chroma-zimage` uses the Apache-2.0 Chroma1 global pass with its own flat
vendor floors; see `docs/chroma1-engine-research.md` for the calibration. An opt-in
profile, `qwen21-zimage`, swaps the global stage for Qwen-Image-2.1 (with
`madebyollin/texture-fix-vae-for-qwen-image-2.1` and `Qwen-Image-2.1-Fun-Controlnet-Union`
Canny); because `Qwen/Qwen-Image-2.1` is released under the Qwen Research License,
`qwen21-zimage` is for non-commercial research, evaluation, and personal use only
(not for commercial use). `--pipeline auto` picks sdxl-zimage for Google,
chroma-zimage for Microsoft, and qwen-zimage otherwise, keeping `auto` commercial-safe.
All are CUDA only.

Since 0.57.0, `qwen21-zimage` includes bounded geometric alignment by default after the shared
Qwen-2.1 global and face stages, accepting a result only when both source MSE and local LPIPS improve.
It retains the Qwen Research License restrictions. Qualified text geometry can
be supplied through the Python API; the CLI does not run automatic OCR. See
[the fidelity profile](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/cli.md#fidelity-profile) for limits and fallback behavior.

```bash
uv tool install --force "remove-ai-watermarks[qwen-zimage]"
remove-ai-watermarks invisible image.png -o clean.png --force
```

| OpenAI example before | OpenAI example after |
| --- | --- |
| [![OpenAI portrait grid before qwen-zimage](https://raw.githubusercontent.com/wiltodelta/remove-ai-watermarks/main/data/synthid/originals/ChatGPT%20Image%20May%2030,%202026,%2010_31_08%20AM.png)](https://raw.githubusercontent.com/wiltodelta/remove-ai-watermarks/main/data/synthid/originals/ChatGPT%20Image%20May%2030,%202026,%2010_31_08%20AM.png) | [![OpenAI portrait grid after qwen-zimage](https://raw.githubusercontent.com/wiltodelta/remove-ai-watermarks/main/docs/images/qwen-zimage/ChatGPT/ChatGPT%20Image%20May%2030,%202026,%2010_31_08%20AM_full_clean.png)](https://raw.githubusercontent.com/wiltodelta/remove-ai-watermarks/main/docs/images/qwen-zimage/ChatGPT/ChatGPT%20Image%20May%2030,%202026,%2010_31_08%20AM_full_clean.png) |

| Gemini example before | Gemini example after |
| --- | --- |
| [![Gemini sign before qwen-zimage](https://raw.githubusercontent.com/wiltodelta/remove-ai-watermarks/main/data/synthid/originals/Gemini_Generated_Image_633uuy633uuy633u.png)](https://raw.githubusercontent.com/wiltodelta/remove-ai-watermarks/main/data/synthid/originals/Gemini_Generated_Image_633uuy633uuy633u.png) | [![Gemini sign after qwen-zimage](https://raw.githubusercontent.com/wiltodelta/remove-ai-watermarks/main/docs/images/qwen-zimage/Gemini/Gemini_Generated_Image_633uuy633uuy633u_full_clean.png)](https://raw.githubusercontent.com/wiltodelta/remove-ai-watermarks/main/docs/images/qwen-zimage/Gemini/Gemini_Generated_Image_633uuy633uuy633u_full_clean.png) |

These exact output files were checked with the matching provider verifiers. That
result applies to these files, not to every seed, image, or future watermark
version.

### Popular formats and invisible watermarks (images, video, audio, text, SVG)

One command (`remove-ai-watermarks all <file> -o <clean>`) handles visible marks,
provenance-triggered invisible removal, and metadata stripping across images
(`PNG`, `JPG`, `WebP`, `HEIC`, `AVIF`, `GIF`, `TIFF`, `JXL`), video (`MP4`, `MOV`,
`M4V`, `WebM`, `MKV`, `AVI`, `FLV`, including 10-bit HEVC/HDR), audio (`WAV`,
`FLAC`, `MP3`, `M4A`, `OGG`, `OGA`, `Opus`, `AAC`, `MKA`), hybrid and vector
`SVG` (C2PA Appendix A.3.3, XMP/IPTC/TC260, and embedded-raster pixel cleaning),
and text (`MD`, `HTML`, `TXT`):

```bash
# Images with invisible watermarks (InvisMark, TrustMark, SDXL DWT-DCT, SynthID)
remove-ai-watermarks all data/fixtures/provenance/microsoft-invismark.png -o microsoft_clean.png
remove-ai-watermarks all data/fixtures/provenance/adobe-trustmark-p.png -o firefly_clean.png
remove-ai-watermarks all data/fixtures/provenance/sdxl-dwt-dct.png -o sdxl_clean.png
remove-ai-watermarks all data/fixtures/provenance/recraft-v3.webp -o recraft_clean.webp

# Hybrid and vector SVG (C2PA A.3.3, XMP/TC260, and embedded base64 rasters)
remove-ai-watermarks all data/captures/2026-12-svg/higgsfield/recraft-v4-1-vector.svg -o recraft_clean.svg
remove-ai-watermarks all data/captures/2026-12-svg/higgsfield/nano-banana-3.svg --preset lossless-fast -o nb3_clean.svg

# Video (Google Veo visible + SynthID video/audio; ByteDance Seedance 10-bit HEVC/HDR)
remove-ai-watermarks all data/fixtures/provenance/google-gemini-omni-app.mp4 -o veo_clean.mp4
remove-ai-watermarks all data/fixtures/provenance/dreamina-seedance-2-mini.mp4 -o seedance_clean.mp4
remove-ai-watermarks video message detect marked.mp4 --scheme videoseal --json

# Audio (AudioSeal, WavMark, Perth, SilentCipher, Google SynthID, Producer.ai, ElevenLabs, Cartesia)
remove-ai-watermarks all track.wav -o track_clean.wav
remove-ai-watermarks all speech.mp3 -o speech_clean.mp3 --vendor elevenlabs
```

See [docs/examples.md](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/examples.md)
for the complete format-by-format guide, or try the interactive presets in the
[Hugging Face Space](https://huggingface.co/spaces/wiltodelta/remove-ai-watermarks).

## Common recipes

### Remove every detected visible mark

```bash
remove-ai-watermarks visible image.png -o clean.png
```

The default `--mark auto` checks all registered visible marks and removes every
match. If the mark is visible to you but the detector misses it, select its
region explicitly:

```bash
remove-ai-watermarks erase image.png \
  --region 1640,1930,400,100 \
  -o clean.png
```

`--region` uses `x,y,width,height` and may be repeated.

### Use a learned fill backend

The `visible` extra uses OpenCV inpainting when no learned backend is installed.
For more difficult backgrounds, the learned-backend extras include the same
pixel dependencies automatically:

```bash
uv tool install --force "remove-ai-watermarks[migan]"
remove-ai-watermarks visible image.png -o clean.png --backend migan
```

```bash
uv tool install --force "remove-ai-watermarks[lama]"
remove-ai-watermarks visible image.png -o clean.png --backend lama
```

### Reduce CUDA memory use

```bash
remove-ai-watermarks invisible image.png -o clean.png \
  --cpu-offload --force
```

CPU offload lowers CUDA memory pressure by moving model components between CPU
and GPU, at the cost of speed.

### Process a directory

```bash
remove-ai-watermarks batch ./images --mode visible
remove-ai-watermarks batch ./images --mode all
```

## What the tool can recognize

Visible mark support includes:

- Google Gemini and Nano Banana visible sparkle watermark;
- Doubao, the Jimeng wordmark and top-left `AI生成` layouts, Qwen, Wan, Kling AI,
  Yuanbao, Dola, WorkBuddy, Baidu, LiblibAI's bottom-center wordmark and compact
  top-left pill, RunningHub, MindVideo AI, Higgsfield AI, CapCut AI, and
  Jianying AI (`剪映AI`) labels;
- the Meta AI wordmark, Dreamina badge and wordmark, TikTok `AI-generated` pill,
  and vivo's top-right sparkle `AI` badge;
- calibrated Microsoft top-right white and beige AI-badge layouts;
- calibrated Italian, Korean, Russian, English, Spanish, French, and Japanese
  Samsung Galaxy AI disclosures;
- a generic brand-less bottom-right `AI生成` fallback for OS/gallery-level
  AI-edit stamps that carry no vendor wordmark of their own (vivo and Xiaomi
  Gallery confirmed); synthetic-only calibration, weaker evidence than the
  vendor-tuned detectors above;
- the OpenArt and Genspark center-frame marks, placed at the frame center rather
  than a corner (provisional calibration; see the supported-signals matrix), and
  Genspark's small bottom-right copy.

Metadata and provenance inspection covers C2PA, EXIF, XMP, IPTC, common
generator parameters in image and video containers, China TC260 AIGC labels,
and several vendor specific signals. Optional decoders add support for open
DWT-DCT watermarks and Adobe TrustMark.

The exact support matrix, including important locale and detector limits, lives
in [supported signals](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/supported-signals.md). The
[synthetic example gallery](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/data/fixtures/visible/README.md) carries one canonical
sample for every registered image and video mark.

## How it works

Visible removal follows three steps:

1. Detect a registered mark in its expected area.
2. Build a mask around the mark.
3. Fill only the masked region with OpenCV, MI-GAN, or LaMa.

Metadata removal uses format aware stripping. JPEG metadata removal preserves
the encoded image scan instead of recompressing it. Native MP4/MOV TC260 values
and keyed generation parameters are blanked without changing box sizes or
media offsets. Other supported containers use their corresponding metadata
path.

Invisible removal through the CLI and high-level API regenerates the image through
a diffusion pipeline. Specialized callers can instead decode and disrupt the
positively identified local Microsoft Paint format with much smaller pixel changes.
Neither path can guarantee that every proprietary verifier will reject every output.

See [supported signals](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/supported-signals.md) and
[known limitations](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/known-limitations.md) for the full technical boundary.

## Python API

The visible-removal API requires `remove-ai-watermarks[visible]`.

```python
import remove_ai_watermarks as raiw

result, removed = raiw.remove_visible("watermarked.png", "clean.png")
print(removed)

report = raiw.remove_visible_detailed("watermarked.png", "clean.png")
print(report.status)  # cleaned | partial | unvalidated | no_watermark

complete = raiw.remove_all("watermarked.png", "clean.png")
print(complete.visible_status, complete.visible_marks)

images = raiw.remove_batch("images", "images_clean", mode="visible")
for item in images.items:
    print(item.source, item.visible_status, item.visible_marks)

provenance = raiw.identify_video("input.mp4")
report = raiw.inspect_video_metadata("input.mp4")
complete = raiw.remove_video_all("input.mp4", "clean.mp4")
print(complete.visual_invisible_action, complete.audio.watermark_status)
batch = raiw.remove_video_batch("videos", "videos_clean")
cleaned = raiw.remove_video_metadata("input.mp4")
synthid_cleaned = raiw.remove_video_invisible("input.mp4", "synthid_clean.mp4")
auto_cleaned = raiw.remove_video_invisible(
    "input.mp4", "auto_clean.mp4", profile="auto"
)  # routes ByteDance/Seedance vs SynthID and prefers CUDA Wan 2.1 when available
seedance_cleaned = raiw.remove_video_seedance(
    "owned-label-cleaned.mp4", "seedance_clean.mp4", quality="delivery"
)  # Seedance pixel reconstruction; handle visible labels first
seedance_complete = raiw.remove_video_all(
    "input.mp4", "seedance-clean.mp4",
    include_invisible=True, invisible_profile="seedance",
)  # supported visible removal, then Seedance pixel reconstruction
wan_synthid = raiw.remove_video_wan(
    "owned-veo.mp4", "veo_wan_clean.mp4", profile="wan21-synthid"
)  # CUDA/MPS 3D Wan 2.1 video diffusion at native resolution (multi-window >193 frames)
print(synthid_cleaned.visual_invisible_action, synthid_cleaned.audio.watermark_status)
visible = raiw.remove_video_visible("input.mp4", "clean.mp4")
print(visible.mark)
veo = raiw.remove_video_visible("veo.mp4", "veo_clean.mp4", mark="veo")
seedance = raiw.remove_video_visible(
    "seedance.mp4",
    "seedance_clean.mp4",
    mark="seedance",
)
dola = raiw.remove_video_visible("dola.mp4", "dola_clean.mp4", mark="dola")
```

The high level API accepts a file path or a BGR NumPy array. For path inputs it
also reads provenance metadata, preserves alpha, and can strip AI metadata from
the written result.

See the [Python API guide](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/python-api.md) for visible removal, the full
`remove_all` and `remove_batch` pipeline, provenance inspection, metadata
stripping, and diffusion usage.

## Agent skill

Coding agents can install the published skill and drive this CLI:

```bash
npx skills add wiltodelta/remove-ai-watermarks --skill remove-ai-watermarks
```

Claude Code can add this repository as a plugin marketplace:

```text
/plugin marketplace add wiltodelta/remove-ai-watermarks
/plugin install remove-ai-watermarks@remove-ai-watermarks
```

Codex reads the same skill through [`.codex-plugin/plugin.json`](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/.codex-plugin/plugin.json), Cursor through [`.cursor-plugin/plugin.json`](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/.cursor-plugin/plugin.json), and Gemini CLI through [`gemini-extension.json`](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/gemini-extension.json).
The skill refuses stock-agency and other third-party paid-asset marks. See
[the agent skill guide](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/agent-skill.md).

## MCP server

`remove-ai-watermarks mcp` serves `identify`, `remove`, `batch`, and one tool per
CLI command as Model Context Protocol tools over stdio, each a thin wrapper
around one CLI command:

```json
{"mcpServers": {"remove-ai-watermarks": {"command": "uvx", "args": ["--python", "3.12", "--with", "remove-ai-watermarks[all,text-draft]", "remove-ai-watermarks", "mcp"]}}}
```

See [the MCP server guide](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/mcp-server.md).

<!-- mcp-name: io.github.wiltodelta/remove-ai-watermarks -->

## ComfyUI

The separate
[ComfyUI Remove AI Watermarks](https://github.com/wiltodelta/ComfyUI-remove-ai-watermarks)
package provides nodes for visible removal, detection, region erasing, and
invisible removal.

## Important limitations

- A missing local signal means unknown, not clean. Proprietary pixel
  watermarks may remain after metadata has been stripped.
  [What each path leaves behind](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/known-limitations.md#what-each-path-leaves-behind)
  lists, per command, what may remain and how to check it.
- Visible removal reconstructs a small region. Results depend on the background
  and selected fill backend.
- Invisible removal changes the whole image and may alter faces, text, or fine
  detail.
- Visible video removal covers the registered video mark set (including Sora 2,
  Veo, Dreamina, Jimeng, Seedance, Doubao, Dola, Hailuo AI, Vidu, Wan, Qwen,
  PixVerse, Luma AI, HeyGen, sync. labs, TikTok AI, Runway, Higgsfield AI, and
  Kling AI; see
  [supported signals](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/supported-signals.md#visible-video-marks)).
  It does not recognize unregistered layouts such as the older Sora Turbo corner
  swirl. The classical OpenCV backend can smear structured backgrounds; use
  MI-GAN or LaMa when recovery quality matters.
- Video SynthID regeneration preserves native resolution, VFR frame timing, and
  10-bit HDR by default, but pixel regeneration is still lossy and can soften
  fine detail. The shipped profiles are oracle-certified against tracked
  manifests (`data/evaluations/video-synthid-oracle.csv`,
  `data/evaluations/video-wan-oracle.csv`), yet no public local decoder can
  certify an arbitrary output at runtime. See
  [known limitations](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/known-limitations.md)
  and
  [video SynthID quality research](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/video-synthid-quality-research.md)
  for calibration sweeps and fidelity probes (`scripts/video_synthid_sweep.py`,
  `scripts/video_fidelity_probe.py`).
- Invisible-watermark removal on images through the CLI and high-level API
  requires NVIDIA CUDA. All image diffusion profiles refuse other devices at
  construction rather than falling back to one that cannot run them. The
  specialized local Paint API, visible removal, metadata stripping, `identify`,
  audio cleaning, and 2D/MPS video regeneration run without CUDA.
- Provider watermark systems can change. Validate important outputs with the
  provider's own verifier when one is available.

## Documentation

Start with the [documentation index](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/index.md).

- [Installation](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/installation.md)
- [CLI guide](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/cli.md)
- [Python API](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/python-api.md)
- [Supported signals](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/supported-signals.md)
- [Known limitations](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/known-limitations.md)
- [Scope, safety, and legal notes](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/legal-and-safety.md)
- [Module internals](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/module-internals.md)
- [Release and distribution](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/release-and-distribution.md)
- [Agent skill](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/agent-skill.md)

Research notes and historical experiments are listed separately in the
[documentation index](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/index.md). They explain past decisions but do not
define the current public API.

## Contributing

Install the development environment and run the project gate:

```bash
uv sync --frozen --extra dev
bash maintain.sh
```

See [module internals](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/module-internals.md) before changing a subsystem
with documented invariants. Report vulnerabilities as described in
[SECURITY.md](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/SECURITY.md).

## License

[Apache 2.0](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/LICENSE). Copyright 2025-2026 wiltodelta.

Made by [Victor Kuznetsov](https://wiltodelta.com/).
