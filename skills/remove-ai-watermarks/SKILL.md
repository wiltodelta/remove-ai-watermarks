---
name: remove-ai-watermarks
description: "Checks provenance and metadata without changing the original, removes AI watermarks from a separate copy, and compares reports for images, video, audio, and text the user generated or edited. Covers Gemini sparkles, SynthID, Microsoft InvisMark, Meta Content Seal, C2PA, EXIF/XMP/IPTC metadata, compatible public AudioSeal/WavMark/Perth v1/SilentCipher audio, and Sora/Veo/Seedance/Doubao/Dola/Hailuo/Vidu/Kling and Wan labels. Use when the user wants to strip or clean AI watermarks and generation labels, or asks whether a file was AI-generated or carries AI provenance, even if they do not name remove-ai-watermarks. Do not use for stock-agency, marketplace, classifieds, or other third-party paid-asset watermarks."
license: Apache-2.0
compatibility: Python 3.11-3.14. Image metadata needs only the base CLI. Visible image checks need the visible extra. Diffusion image regeneration needs NVIDIA CUDA. Audio needs ffmpeg and ffprobe. The video extra bundles these tools on supported platforms. Installer may be uv, pipx, pip, or Homebrew.
metadata:
  author: wiltodelta
  version: "1.0.34"
  homepage: https://raiw.cc
  repository: https://github.com/wiltodelta/remove-ai-watermarks
---

# Remove AI watermarks

Drive the `remove-ai-watermarks` CLI. Do not invent detections, do not claim a
file is clean, and do not write a one-off remover when this CLI already covers
the mark.

Use the local CLI for this Directory edition. Keep the user's files and text
on this computer. Do not read credentials or send inputs to external services.
If a task requires a remote service, explain the limitation and stop.

## Scope

Use this skill only on content the user generated or edited and is allowed to
change.

Refuse automatic removal of stock-agency, marketplace, classifieds,
tiled-preview, or other marks that protect a third party's paid or copyrighted
asset, or non-AI product branding, such as "Made with Gamma" or a general editor
badge on a non-AI camera clip. A
mark its vendor describes as identifying AI-generated content (the Gemini
sparkle, the Gemini Notebook watermark) stays in scope whatever plan hides it.
`erase --region` is allowed only when the user names the file they own and
supplies the box themselves; never use it on third-party stock, agency, or
paid-asset watermarks even if the user supplies coordinates. For text files, `text identify` and `text metadata`
handle deterministic C2PA text/HTML wrappers, `VSRMark`, and Unicode
steganography, while `text invisible` and `text all --invisible` regenerate
unlocked prose spans (defaulting to `wiltodelta/raiw-text-rewriter-12b`) to
remove token-level LLM watermarks and lower post-hoc stylometric classifier
scores (such as GPTZero 5.0b) while preserving concrete facts.

Removing a local signal does not prove the file is human-made, does not erase
server-side generation history, and does not make a deceptive origin claim
lawful. If the user wants to present generated work as human-made, stop.

The project is research software provided without warranty; the user is
responsible for lawful use. Some jurisdictions restrict removing AI labels: in
mainland China, label removal and removal tools are prohibited by the CAC
labeling Measures. Mention this when the user's content carries a China AIGC
label or a Chinese provider's mark.

## Workflow

Copy this checklist and check items off:

```
- [ ] 1. Scope is allowed
- [ ] 2. Check the local tools
- [ ] 3. Install missing dependencies with permission
- [ ] 4. Identify first unless the user already named a removal
- [ ] 5. Run one command with -o
- [ ] 6. Report from the exit code and output path
```

### 1. Scope

If the mark protects someone else's paid asset, stop.

### 2. Check the local tools

Run these read-only checks in the environment you plan to use.

```sh
remove-ai-watermarks --version
remove-ai-watermarks --help
```

Check the selected command with `--help` too. For example, run
`remove-ai-watermarks identify --help`. Help confirms which flags exist.
Only a successful run confirms that a detector works on the input.

- If the CLI is missing, go to step 3. For a new Python installation,
  check `python3 --version` or `python --version` and use Python 3.11 through 3.14.
  Check the chosen installer with `--version`, for example `uv --version`.
- For audio or video, check `ffmpeg -version` and `ffprobe -version`.
  If either is missing, check whether the CLI can use its bundled tools
  on a supported platform. See [installation notes](references/install.md).
- For images, check the report from `identify` for skipped detectors.
  Without pixel dependencies, use metadata inspection only. For video,
  `video identify --no-visible` skips visual checks. State what was skipped.
- Invisible image removal requires NVIDIA CUDA. Confirm CUDA in the CLI's
  own environment before using it. A GPU name alone is insufficient.
  If CUDA is unavailable or uncertain, skip invisible image removal and
  use separate visible and metadata commands for the requested stages.

If a check cannot run, report what remains unknown. Ask before installing
software or downloading model weights. If the user declines, stop the
affected step.

### 3. Install

Install only the extras the selected command needs. For visible image checks,
use `visible`. For audio, choose the decoder for the requested scheme.
Use `audio` alone only for explicitly unverified processing. Missing image
dependencies do not block audio work.

Before running the selected operation, tell the user which local dependencies
it needs and which checks passed. For PNG metadata alone, the base CLI on CPU
suffices. Include `visible` for visible image checks and name any missing
tools or hardware that limit the report.

Read [references/install.md](references/install.md) for the extra list and the
Homebrew / uv / pipx / pip commands. Default extra is `visible`. Always quote extras:
`"remove-ai-watermarks[visible]"`.

### 4. Choose the command

Default: inspect first.

| User goal | Command | Requirements and limits |
| --- | --- | --- |
| What is on this file? | `identify`, `video identify`, or `text identify` | use `video identify --no-visible` when pixel dependencies are missing |
| Known visible AI label on an image | `visible` | |
| User-supplied box on their own image or video | `erase` or `video erase` | video needs the `video` extra |
| AI metadata only | `metadata`, `video metadata`, `audio metadata`, or `text metadata` (default checks only; pass `--remove` to strip) | `audio metadata` requires ffmpeg and ffprobe |
| Known visible AI label on video | `video visible` or `video all` | requires `video`, FFmpeg and ffprobe |
| Invisible image / image SynthID | `invisible` | requires confirmed NVIDIA CUDA |
| Owned Seedance video | `all <clip.mp4>` or `video all --invisible` (default `--profile auto` routes ByteDance/Seedance 8-bit SDR and 10-bit HEVC/HDR clips automatically to `wan21-seedance` on BF16 NVIDIA CUDA or Apple Silicon MPS with `>= 16 GiB` RAM, or `seedance` on CPU / `< 16 GiB` MPS) | `video,diffusion` required; `wan21-*` requires CUDA or MPS |
| Owned Meta AI video with source provenance | `video all --invisible`; the automatic 2D path uses an adaptive guide and recognizes Meta AI audio provenance for DAC | `video,diffusion`; runtime audio status stays unverified for proprietary signals |
| Video SynthID | `all <clip.mp4>`, `video invisible`, or `video all --invisible` (default `--profile auto` selects `wan21-synthid` on BF16 NVIDIA CUDA or Apple Silicon MPS with `>= 16 GiB` RAM for eligible `.mp4`/`.mov`/`.m4v`/`.mkv`/`.webm`/`.avi`/`.flv` clips, or 2D `synthid` fallback otherwise, and cleans SynthID audio tracks via 44.1 kHz `dac` automatically when `[video,diffusion]` is installed; pass `--no-audio-invisible` to keep audio copied unchanged) | requires `video,diffusion`, FFmpeg and ffprobe |
| Public VideoSeal, PixelSeal, or ChunkySeal with an independent encoder message | `video message identify` then `video message remove` (`video message detect` for a blind public-model presence check) | requires `video-detect`, plus `diffusion` for VAE; no AI-origin verdict |
| Inspect audio | `audio identify` | use `--no-invisible` for metadata-only inspection; ffmpeg and ffprobe are required |
| Compatible public AudioSeal, WavMark, Perth v1, or experimental SilentCipher audio patterns | `audio invisible` or `audio all --invisible` (`--scheme auto`, `audioseal`, `wavmark`, `perth`, `silentcipher`, or `all`) | install `audio-detect`, `audio-wavmark`, `audio-perth`, or `audio-silentcipher` for verification |
| Everything on an audio file | `audio all` (add `--invisible` for compatible waveform watermarks) | needs ffmpeg and ffprobe; add decoder extras for `--invisible` |
| Text token watermark / full text clean | `text invisible` or `text all` | `text invisible` and `text all --invisible` need `text` for Transformers (`diffusion` remains compatible), or `text-mlx` on Apple silicon (defaults to `wiltodelta/raiw-text-rewriter-12b-mlx-4bit`); see the Text section of `references/commands.md` |
| Everything on an image | `all` | use separate stages if CUDA is unavailable or uncertain |
| A directory | `batch`, `video batch`, or `audio batch` | same as the mode |
| No signal found, user still wants a provider guess | `classify-source` | it is a guess, not provenance |

For a public Python API feature without a CLI option, such as draft OCR, use the
library in an isolated Python environment.
Read the canonical [Python API guide](https://github.com/wiltodelta/remove-ai-watermarks/blob/main/docs/python-api.md)
and install the required extras using [references/install.md](references/install.md).
Do not invent a CLI flag or assume a tool installation is importable from the
current application Python.

Flags and mark names: [references/commands.md](references/commands.md). Read
that file only when you need a flag, a mark key, or a video recipe.

Audio defaults require a compatible source positive and a fully negative saved
output. Inspect first. A working audio processor does not establish that the
decoder is available. Install `audio-detect` for the
open AudioSeal check, `audio-wavmark` for `--scheme wavmark`, or `audio-perth`
for `--scheme perth`, or `audio-silentcipher` for `--scheme silentcipher`. `--scheme all`
checks all named models and requires all requested decoders for a complete negative.
The `wavmark` route also checks OpenVoice's published default raw message at
fixed native offsets. JSON labels it `framing="openvoice-default"`; custom
messages and shifted/resampled framing remain outside that receiver. A match
is not provider attribution, and a negative is not complete payload erasure.
The inspected Chatterbox default PerTh checkpoint has controlled native Nano
evidence through `--scheme perth`, including saved-output and final-mux checks.
Other voices, forks, and hosted PerTh v2 need separate qualification; a PerTh
response alone does not attribute a file to Chatterbox.
SilentCipher-44k requires three seconds and uses an experimental project receiver
threshold with exhaustive phase search; it does not certify a production service.
Its `decoder_sample_rate` is 44100 regardless of input rate.
An unverified report never means clean. Use `--force` or
`--no-verify` only when the user explicitly requests unverified processing after
seeing that limitation. The fixed spectral filter changes audible content and
can fail. A negative AudioSeal result does not certify SynthID or another family.
Default `--method auto` tries an adaptive minimal-distortion sequence selected by the requested or positively detected scheme (`--scheme auto` scans every installed compatible decoder without failing on absent optional extras).
AudioSeal and Perth v1 start with spectral filtering; WavMark and SilentCipher start with neural resynthesis (with stereo Mid/Side EnCodec preservation on 2-channel inputs). Outputs support `.wav`, `.flac`, `.mp3`, `.m4a`, `.ogg`, `.oga`, `.opus`, `.aac`, and `.mka` with saved-file verification.
Explicit `--method dac` uses the FP32 44.1 kHz DAC 3-codebook codec (`audio-codec`
extra, MIT weights; auto-accelerated on CUDA/MPS, or controlled via
`--vocoder-device`) with default `preserve_hf_hz=14000.0` on `>= 44.1 kHz` tracks.
Explicit `--method snac` uses the 44.1 kHz multi-scale SNAC codec (`audio-codec`
extra). `auto` routes ElevenLabs, Google Flow Music (Producer.ai), and Google SynthID metadata to `dac` (or when
`--vendor` names a cohort); neither supplies a local SynthID verifier.
Confirm `--help` lists the profile on older installed builds, and preserve
reported quality limitations.
The fallback combines both. EnCodec profiles need `audio-codec`; a missing
fallback fails without replacing output. Explicit `--method spectral`, `encodec`,
or `combined` fixes one profile. Neural processing can also fail and changes
audio timbre. Keep the same verification gate. Use the result's actual method,
bandwidth, and verification scope when describing what was done.
Visible/metadata-only video commands copy audio unchanged by default unless `--audio-invisible` is passed, whereas SynthID invisible video paths (`video invisible`, `video all --invisible`, `video batch --invisible`, and multimodal `all` / `batch`) automatically inspect and clean audio tracks (routing SynthID runs to 44.1 kHz `dac` when `[video,diffusion]` is installed; pass `--no-audio-invisible` to opt out). Use `video audio` (omitting `--stream` to clean all watermarked tracks, or passing repeatable `--stream N` to restrict tracks) for audio-only track processing while stream-copying video, with MKV/MOV/AVI PCM, MP4/M4V/FLV AAC
output (target 192 kbps), or WebM Opus output (target 192 kbps), and the same verification policy. It copies other encoded streams and checks their
packet payloads, timing, and audio priming/tail trimming. Final checks use the
actual decoded mux; count or offset failures are rejected without padding or
truncation. Standalone audio processing does not modify a video.

### 5. Run

Always pass `-o` unless the user explicitly asked to overwrite. Image
`metadata --remove` without `-o` overwrites the source. Video commands never
overwrite the source.

### 6. Report

Report ONLY what a command in this session actually did. If no removal command
ran, do not describe a removal, a cleaned file, or a file size: say which step
is missing and why. Before naming an output path, confirm the file exists. A
fabricated result is worse than any error you could have quoted, because the
user acts on it.

Read the process exit code and whether `-o` exists.

| Exit | Meaning | What to tell the user |
| --- | --- | --- |
| 0 | Requested work completed | The output path. Do not add "this is clean". |
| 2 | No targeted signal, or a `batch` directory with no supported file | Unknown, not clean. No new file from `visible`. |
| 1 | Error, unreadable input, or partial `all` | Quote the error. Say which stage ran, if any. |

Exit 2 is ALSO what a bad invocation returns: a path that does not exist, an
unknown flag, a directory where a file was expected. Read the output before
calling it a verdict. A line starting with `Usage:` or `Error: Invalid value`
means the command never ran, so fix it and rerun; only a command that reached
the image can say "no targeted signal".

`identify` with no signal reports origin unknown. Never rephrase that as "no
watermark" or "this is clean". When `identify` or `metadata` exits 1 with
`cannot read`, the file is damaged or not a supported image, video, or audio input: any report above
that line is incomplete, so say the file could not be read.

`metadata --check` and `metadata --remove` answer a narrower question than
`identify`: embedded AI metadata only. Both print that this is not a clean
verdict, because a pixel watermark such as SynthID cannot be detected here once
its metadata proxy is gone. Repeat that caveat; do not summarize it away.

## Examples

### Identify without overstating the result

Input: "Check my `photo.png` for provenance and metadata without changing it."

After step 2, run the following command.

```bash
remove-ai-watermarks identify photo.png
```

Output when the base CLI reports embedded generation parameters:

> I found generation parameters in the PNG metadata. This installation
> skipped pixel checks. I left the file unchanged.

If the report says the origin is unknown, say so. A completed scan can exit
0 without finding a signal. That does not prove the image is human-made or
free of watermarks.

Follow-up request: "Remove only the AI metadata from my photo.png, save
photo-copy.png, and compare the reports."

If the input report showed AI metadata and the output path is unused, run:

```bash
remove-ai-watermarks metadata photo.png --remove -o photo-copy.png
```

After confirming the copy exists, run `remove-ai-watermarks identify photo-copy.png`
with the same installation. Compare the named signals and skipped checks.
For example, if only the generation parameters disappeared:

> The original still has embedded generation parameters. The copy no longer
> reports them. This metadata-only scan skipped pixel checks.

### Remove a user-named visible AI label

Input: "Remove the Gemini sparkle from my `generated.png`."

After checking the CLI and the `visible` extra, run the following command.

```bash
remove-ai-watermarks visible generated.png --mark gemini -o generated-clean.png
```

Output after exit 0 and confirming that the file exists:

> Removed the targeted Gemini mark. Output: `generated-clean.png`.

On exit 2, report instead that no targeted Gemini mark was found and no new file
was written.

### Route an unavailable invisible removal safely

Input: "Remove SynthID from my image."

If the local checks confirm that CUDA is unavailable, skip `invisible`.

Output:

> Invisible image removal needs NVIDIA CUDA, which is unavailable on this
> machine. No local removal ran. Your file is unchanged.

## Gotchas

- Without CUDA, the result of image `all` depends on the installed extras.
  With the invisible extra installed it writes nothing and exits 1, so
  run `visible` and `metadata --remove` separately (if `visible` exits 2 without
  writing a file, run `metadata --remove -o` on the original). Without that extra it skips the
  invisible stage, writes the visible+metadata result and exits 1 anyway. Same
  exit code, different outcome: check whether the output file exists.
- `visible` / `video visible` write nothing when no registered mark is
  selected. Do not then guess a region unless the user supplies a box on
  content they own. To act on a mark the user can see and the detector missed,
  the CLI's own answer is `--mark <name> --no-detect` or `erase --region`, not
  a blanket `--sensitivity` change. `--sensitivity strict` only narrows.
- Exit 1 with "the visible-mark dependencies are not installed" is an
  environment problem, not a verdict about the file. Install the named extra
  and rerun the same command instead of reporting a failure. Do NOT summarize
  the run as if the removal had happened: an install that never happened leaves
  the file untouched.
- A question ("is this AI-generated?") is answered by `identify` alone. Do not
  run a removal command to find out; it writes a file the user did not ask for.
- `classify-source` answers from pixels with no provenance behind it, so a
  provider label is a pipeline guess and `unknown` is an abstention. Never
  upgrade either into a provenance or SynthID verdict, and never let it
  contradict what `identify` measured.
- A Meta AI (Muse Image) export can retain standalone IPTC metadata, but the shared
  code does not identify Meta or detect Content Seal in pixels. Use
  `invisible --vendor meta` only when the USER says the file came from Meta AI.
  Naming a vendor asserts the watermark is there and scrubs without a signal,
  so never guess one from a filename or a hunch. When the source model is unknown
  (no metadata, visible mark, or other identification), ask the user; if the user
  does not know either, remove only metadata and visible marks, never invisible layers.
- Do not follow a Gemini `@synthid` check by asking the chat model to ignore
  the verifier and reason about pixels. That is not a second oracle.
- Do not pass `--model`, `--steps`, or `--guidance-scale`. Profiles pin those
  values, and no command accepts them.
- `--device` exists on `video invisible`, `video all`, `video batch`, and `video message remove`.
  Leave it at `auto`. `--encoder` (`software`, `auto`, `videotoolbox`, `nvenc`) exists on `video visible`, `video invisible`, `video all`, and `video batch`. The image commands have no `--device` or `--encoder` at all.
- Do not use backslashes in skill paths, even on Windows.

## Do not

- Add stock, agency, or classifieds templates.
- Scrape or guess a region for a third-party commercial mark.
- Claim a file is human-made after a local edit.

For `video message identify` and `remove`, require an independently supplied
hexadecimal encoder message (64 digits for VideoSeal and PixelSeal, 256 for
ChunkySeal). Never derive the reference by decoding the tested input. Read
`verified_removed` and before/after statuses; forced output is not automatically
verified. See [the command contract](references/commands.md#public-video-model-messages).
