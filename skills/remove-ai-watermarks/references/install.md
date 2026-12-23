# Install extras

# Contents
- Installers
- Extra list
- Notes

## Installers

Check the chosen installer with `--version` before using it. Quote every extra
list. Forward slashes only.

uv:

```bash
uv tool install --force "remove-ai-watermarks[visible]"
```

pipx:

```bash
pipx install --force "remove-ai-watermarks[visible]"
```

pip (into the active environment):

```bash
python3 -m pip install --upgrade "remove-ai-watermarks[visible]"
```

On Windows, `python` may exist when `python3` does not.

Homebrew is available on macOS and Linux. Its default installation includes
`visible`. Every published extra has a matching `--with-<extra>` option:

```bash
brew install wiltodelta/tap/remove-ai-watermarks
brew install wiltodelta/tap/remove-ai-watermarks --with-video --with-diffusion
brew install wiltodelta/tap/remove-ai-watermarks --with-all
```

Use `--without-default-extras` for the base metadata-only package, or combine it
with explicit `--with-<extra>` flags for an exact minimal selection. List current
options with `brew options wiltodelta/tap/remove-ai-watermarks`. Add features using
`brew reinstall` with the flags; Homebrew preserves previous flags on reinstall
and upgrade. Removing old extras requires uninstalling and installing again with
the complete desired selection. Backend hardware requirements remain unchanged.
For every public optional backend, select `all,text-draft` with
pip/uv/pipx, or combine `--with-all --with-text-draft` in
Homebrew. Prefer Python 3.12 for this complete selection; optional backends can
have narrower Python and platform support than the base package.

When the user asks for Homebrew, use that route. A missing pixel stack can be an
older or explicitly metadata-only build; it does not mean Homebrew lacks extras.
Without pixel extras, `batch --mode metadata`, `video metadata`,
`video identify --no-visible`, and `video batch --mode metadata` still work.

After installation, repeat step 2 of SKILL.md. Run the requested inspection
and read its caveats before reporting which detectors ran.

For local library features, use a separate virtual environment with the
required extras. A CLI installed with uv tool, pipx or Homebrew runs in its
own environment.

Read the [Python API guide](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/python-api.md)
for signatures and constraints. OCR proposals need operator verification before
they become verified-text manifests. Installing the Directory plugin provides
instructions only. Check the local CLI, extras and model weights separately.

## Extra list

| Need | Extra |
| --- | --- |
| Image/video/text metadata inspect and strip | no extra |
| Text token-watermark regeneration, default Transformers backend | `text` (`diffusion` also remains compatible) |
| Text regeneration with Apple silicon MLX (default `wiltodelta/raiw-text-rewriter-12b-mlx-4bit`) | `text-mlx` |
| Image identify, `visible`, `erase` | `visible` |
| HEIC / HEIF / AVIF pixels | add `heif` |
| Public known-message VideoSeal/PixelSeal/ChunkySeal | `video-detect`, plus `diffusion` for VAE, ffmpeg and ffprobe |
| Audio metadata inspection (`--no-invisible`) | no extra, plus ffmpeg and ffprobe |
| CPU audio processing without verification | `audio`, plus ffmpeg and ffprobe |
| Neural audio resynthesis (`--method encodec`, `combined`, `dac`, `snac`, or an automatic neural profile) | add `audio-codec`; auto-accelerated on CUDA/MPS; retain the decoder extra for verification |
| Compatible open AudioSeal checks and verified audio processing | `audio-detect`, plus ffmpeg and ffprobe |
| Experimental SilentCipher-44k (`--scheme silentcipher`) | `audio-silentcipher`, plus ffmpeg and ffprobe; minimum three seconds, complete documented phase grid; neural removal also needs `audio-codec` |
| Public Perth v1 checks (`--scheme perth`) | `audio-perth`, plus ffmpeg and ffprobe |
| Public WavMark checks (`--scheme wavmark`) | `audio-wavmark`, plus ffmpeg and ffprobe; neural removal also needs `audio-codec` |
| Audio-only processing inside video (`video audio`) | Same audio extras, no `video` extra |
| Video identify / visible / all / batch | `video` (includes FFmpeg and ffprobe) |
| Seedance video (`--profile seedance`) | `video,diffusion` (includes FFmpeg and ffprobe) |
| 3D Wan 2.1 video (`--profile wan21-synthid`, `--profile wan21-seedance`) | `video,diffusion`, plus NVIDIA CUDA or explicit Apple Silicon MPS (Apache-2.0 weights) |
| Video SynthID (`video invisible`) | `video,diffusion` (includes FFmpeg and ffprobe) |
| Invisible images | `qwen-zimage`, plus NVIDIA CUDA |
| Learned image/video fill | add `migan` or `lama` |
| Verified text restoration (Python API `text_manifest`) | add `text-restoration` |
| Open DWT-DCT detect | add `detect` |
| 10-provider source-pipeline classifier (`classify-source`) | add `source-classify` |
| Adobe TrustMark | add `trustmark` |
| Every production extra on this Python | `all` |

`all` the extra and `all` the command are different. The extra installs
backends. The command runs visible, then invisible when available, then
metadata.

ffmpeg is required to write cleaned video and to strip non-ISOBMFF containers
(MKV, WebM, AVI, FLV). The `video` extra installs an offline binary bundle for
Windows x64, macOS 12+ Intel/Apple Silicon, and Linux glibc 2.28+ x64/ARM64.
No separate FFmpeg installation is needed there. The library prefers a complete
system FFmpeg/ffprobe pair, then uses the bundle without changing `PATH` or
fetching executables at runtime. First use extracts into the user cache, so the package directory can be read-only.
If the system tools are missing, use the requested local inspection to check
whether the bundle works. Image work does not need FFmpeg.

Invisible image removal refuses CPU and MPS at construction. There is no
fallback profile.
