# Known limitations

This page describes current product limits. Historical measurements and
superseded experiments live in the research archive listed in
[the documentation index](index.md).

## What each path leaves behind

No command produces a "clean" verdict. Each one removes a specific layer, and
the remaining layers need their own check.

| Path | Removes | May remain | How to check what remains |
| --- | --- | --- | --- |
| `metadata --remove`, `video metadata --remove` | Supported AI metadata: C2PA manifests, TC260 labels, IPTC AI fields, app-export JSON, generation parameters, plus in-place H.264/HEVC AI SEI (`kling-ai`, C2PA, TC260 `AIGC`) and AV1 `OBU_METADATA` (`ai_obu`) scrubbing | Every pixel and audio watermark (SynthID, Meta Content Seal, InvisMark, TrustMark, DWT-DCT). A C2PA soft binding can still lead a resolver to a manifest stored remotely. Unrecognized proprietary bitstream payloads stay untouched | `identify` re-reads the metadata. Only the provider's verifier can confirm a pixel watermark. The pixels are not regenerated, so an AI-image classifier scores the output the same as the input |
| `visible`, `erase`, `video visible`, `video erase` | The selected label region, refilled. AI metadata too, unless `--keep-metadata` is given | Any invisible watermark across the rest of the frame. The fill can leave a visible patch on structured backgrounds | Look at the output. Use `identify` for metadata and the provider's verifier for invisible marks |
| `invisible`, `all`, `video invisible` | Regenerates pixels to disrupt invisible watermarks across images, embedded base64 rasters inside hybrid SVGs (preserving RGBA alpha and vector markup), and video; on SynthID video paths (`video invisible`, `video all --invisible`, `video batch --invisible`, `all`) also cleans audio tracks via 44.1 kHz DAC by default when `[video,diffusion]` is installed. `all` also removes visible marks and metadata | No local decoder confirms that SynthID is gone from a given file, and the outcome depends on content and seed. Passing `--no-audio-invisible`, using Seedance-only profiles on clips with non-public third-party AI voice-over/music, or running without `transformers`/`scipy` copies unverified audio unchanged | The provider's verifier, such as Google's SynthID Detector or OpenAI's provenance check (Gemini scores visual and audio tracks independently). A pass there says nothing about AI-image classifiers |
| `text metadata --remove`, `text all` | C2PA 2.x SVG Appendix A.3.3 (`<metadata><c2pa:manifest>`), SVG `<metadata>` XMP/IPTC/TC260/remote C2PA, embedded SVG base64 raster AI metadata (`<image>`, `<feImage>`, CSS `url(...)`, `<foreignObject><img>`), C2PA 2.3/2.4 text/HTML wrappers (`C2PATXT\0`, ASCII armor, HTML `<head>` C2PA), `VSRMark` (`VSR1`), Unicode Tags, and zero-width steganography | Token-level statistical LLM watermarks (Google `SynthID-Text`, Anthropic Claude Fable 5.1/5.2 and Mythos 5.1/5.2, OpenAI GPT-6 Astra `textGrain`, KGW, Unigram) live in token choices, not hidden characters; metadata-only commands leave pixel-level watermarks (such as Google SynthID, verified `detected` on metadata-stripped `SVG_LAYERING` foreground RGBA PNGs) inside embedded SVG rasters intact (use `all`, `visible`, or `invisible` on `.svg` for embedded-raster pixel cleaning) | `text identify` / `identify` re-reads wrappers and SVG metadata; `text invisible` or `text all --invisible` regenerates unlocked prose spans while locking code, math, SVG blocks, and URLs |
| `identify`, `video identify`, `audio identify`, `text identify` | Nothing | Not applicable | `unknown` means no supported local signal was found (`video identify --invisible` and `video identify --audio` check compatible open video/audio decoders only, not proprietary SynthID or Seedance). Declared C2PA or vendor watermark schemes may still appear in `invisible_watermark_hints`; this is not a clean verdict |

AI-image classifiers are a separate question from provenance. They score how
the pixels look rather than read a mark, and none of these paths targets them.

## Pixel classification

`classify_source` / `classify-source` is an abstaining 10-provider source-export,
model-version, and calibrated binary synthetic-image classifier (`openai`,
`google`, `bytedance`, `flux`, `stable_diffusion`, `meta`, `midjourney`,
`ideogram`, `firefly`, `xai`), not a provenance verifier or SynthID detector.
Exact provider attribution fires only while the pixels still carry a supported
export or social-recompressed signature; foreign square-resize/container
transcoding, generators outside those 10 families, and images smaller than
`256x256` leave `label` as `unknown`, while `synthetic_detected` and
`synthetic_probability` still evaluate binary synthetic detection on valid
images (`>= 256x256`). Microsoft is not a pixel class (Bing DALL-E exports score as `openai`
and Designer Imagen exports score as `google`). Its provider label is not
evidence that SynthID is present, and `unknown` is not evidence that SynthID is
absent (`watermark_truth="unknown"`). The command is never started by
`identify`, does not alter provenance verdicts, and does not run cleanup. Full
guide: [source-pipeline classification](source-classify.md).

## Visible removal

### Fill quality depends on the background

Visible removal changes only the selected mask, but the hidden pixels still
have to be reconstructed.

- OpenCV is fast and requires no model download. It works well on flat
  backgrounds but
  can smear texture or repeated structure.
- MI-GAN is a lighter learned backend. It can improve natural texture but may
  ghost or invent structure.
- LaMa is the heaviest learned backend and is generally the strongest option
  for difficult backgrounds.

`--backend auto` selects LaMa when available, then MI-GAN, then OpenCV.

No backend can recover detail that is completely hidden by an opaque mark. A
successful detection therefore does not guarantee a visually perfect fill.

### Post-fill validation is not a visual-quality oracle

Automatic visible removal checks each result once with the same detector and
reports `cleaned`, `partial`, or `unvalidated`. `partial` means an accepted
detection still overlaps the region that was filled. This can catch a residual,
but it cannot prove that reconstructed texture, text, or structure looks natural:
the validator measures mark evidence, not perceptual quality, and it is not
independent from the detector that selected the mark.

The check is deliberately read-only. It does not enlarge the mask or trigger a
second fill. Mask quality and backend choice must be improved before the single
fill; a post-fill retry can compound blur or invented detail without removing
the detector signal.

### Automatic detection covers registered variants only

The registry contains vendor and locale specific templates. A redesigned mark,
an unsupported locale, a different position, or a crop may be missed.

Known examples:

- The Microsoft detector covers the calibrated top-right white badge and beige
  `Made with AI` pill. Microsoft's
  [documented feature](https://support.microsoft.com/en-us/topic/include-a-watermark-when-content-from-microsoft-365-is-ai-generated-b00a656e-ae61-4692-8086-67d004421030)
  can instead use a Copilot icon, `AI-Generated` text, or another position.
- The generic `AI生成` template misses some dark, boxed, and longer
  `内容由AI生成` labels. Metadata may still report AI provenance; these visible
  variants need independent calibration before automatic removal. Doubao's
  bottom-right template also remains specific to its measured glyph layout,
  although it now handles marks tinted by saturated backgrounds.
- Samsung detection is calibrated for the Italian
  `Contenuti generati dall'AI`, Korean `AI로 생성한 콘텐츠`, Russian
  `Содержимое, сгенерированное ИИ`, English `AI-generated content`, Spanish
  `Contenido generado por IA`, French `Contenu généré par l'IA`, and
  Japanese `AIで生成されたコンテンツ` text variants.
- The Jimeng top-left pill has a weak visual detector and is intentionally
  subject to additional product and background checks.
- The compact LiblibAI top-left pill is generic on its own. Automatic removal
  requires LiblibAI metadata or the bottom-center wordmark and a flat footprint;
  `--sensitivity strict` leaves this corroboration-only component untouched.
- Kling AI support covers the calibrated variants rather than every Kling AI label.
- Dreamina's boxed `AI` badge (top-left) is registered for both video
  (`dreamina` in `video visible`) and still images (`dreamina` in `visible`,
  since CLI 0.83.10, plus its companion `Dreamina AI` wordmark when present);
  regulator-defined disclosure icons (EU Code of Practice Annex 1) remain out
  of scope; see [legal-and-safety.md](legal-and-safety.md).
- The Gemini sparkle detector scores up to 0.67 on non-Gemini images (whiteboard
  photos, UI screenshots, digital art, wood grain), while real Gemini sparkles
  start near 0.55. Both `identify` and the file-backed visible removal paths
  (`visible`, `all`, `batch`) drop a sparkle when trusted provenance names
  another AI vendor, for example a valid non-Google C2PA claim or a registered
  TC260 producer (and `identify` records a caveat). Without trusted provenance
  or on bare array inputs, the false positive stays in both paths. Google
  metadata does not lower the gate either, so a faint or moved sparkle under
  the strict gate (0.5) stays in the image; on the 2026-12-08 corpus replay that
  gate band held a real sparkle in 1 of 11 Google-metadata images.
- The Dola detector's glyph-detail check rejects most bold Latin text in the
  bottom-right corner, but text whose strokes resemble `Dola AI` closely enough
  still passes it. On the 2026-12-09 corpus replay one such caption remained
  among 151 Dola detections.

Use `erase --region` when you can see and select an unsupported or missed mark.

### Strict and automatic sensitivity trade recall for precision

`--sensitivity strict` uses the visual gate alone. The default `auto` mode may
relax a mark only when metadata or a confidently detected sibling mark
corroborates the same product.

There is no blanket "this image is AI" relaxation. That information does not
identify the vendor, mark, or location and caused unacceptable false
detections in the removed experimental mode.

## Invisible removal

### Invisible processing changes pixels

Most invisible removal does not decode and delete a payload. It regenerates the
image through a diffusion pipeline. Faces, text, colors, and fine detail can
change even when the watermark is successfully disrupted.

The local Microsoft Paint `Watermarker.dll` format is a narrower exception. Its
direct path validates the repeated message and can require agreement with the
signed C2PA UUID before rewriting confirmed carriers without redrawing the image.
It still changes many pixels slightly, deliberately leaves an inverted periodic
signal, and has no external detector that recognizes the positive control. The
supported claim is therefore local payload invalidation, not certified removal by
Microsoft.

Adobe TrustMark also has a direct neural removal path in
`trustmark_detector.remove_trustmark` (`trustmark` extra) using the upstream
variant-matched removal network (`P`, `Q`, or `C`). It writes atomically only
after the re-encoded output no longer passes the durable re-encode gate for that
variant. Like the local Paint path, it is an explicit library helper rather than
the default `invisible` diffusion pipeline.

Text, tables, and UI screenshots are the worst case for a forced scrub: the
model redraws glyphs as plausible-but-wrong shapes. Do not run the invisible
stage on such content unless a locally-detectable invisible signal exists.
The default `all`, `invisible`, and `batch` commands already skip it then, and
`visible` (which strips AI metadata by default) or `metadata` alone never
redraws a glyph outside the filled watermark box. `--force` is for content you
know carries a pixel watermark despite no local signal; on a clean screenshot
it only buys distortion. Preserving or pasting back the original text pixels
during a real scrub is deliberately not offered: an invisible watermark such
as SynthID lives in the pixels everywhere, including inside the glyphs, so
frozen text regions would keep the watermark
([text protection research](text-protection-research.md)).

`qwen-zimage` is the default profile (Apache-2.0). `qwen21-zimage`, `sdxl-zimage`,
and `chroma-zimage` keep the same face stage and swap the global model (`qwen21-zimage`
uses `Qwen/Qwen-Image-2.1` under the non-commercial Qwen Research License, for research
and personal use only). `auto` picks sdxl-zimage for Google provenance, chroma-zimage
for Microsoft, and qwen-zimage otherwise, keeping `auto` commercial-safe.
All are CUDA only.
Qwen-Image-2512, Qwen-Image-2.1, and SDXL condition the global stage on a canny edge
map, which preserves structure but not identity or exact texture. Chroma1 is a plain
strength pass without Canny.
There is no blanket fidelity ordering across providers or content types. At the
current Google operating points, however, the 2026-09-15 three-carrier replication
favored `sdxl-zimage` in whole-image metrics, localized face-crop LPIPS, and seven
manually verified prominent CJK text regions. It retained 13/14 target lines exactly,
versus 7/14 for Qwen and 4/14 for Chroma. ArcFace identity was less decisive against
Qwen: SDXL won three of four scene-seed pairs and lost one, too few pairs for a
significant result. A separate 18-face carrier at the current floors favored SDXL
on ArcFace identity and whole-frame similarity in both seeds, while Chroma narrowly
won face-crop LPIPS. SDXL also won a no-face/no-text photographic carrier, but Qwen
won LPIPS on a flat graphic; one carrier cannot support content-adaptive routing.
All three profiles regenerated fine newspaper body copy as pseudotext, so the result
selects a relative Google default rather than promising exact face or text
preservation. Both models are large, slow, and may still alter small text or difficult
faces. The general fidelity corpus and its OCR caveats are tracked in
[`data/evaluations/fidelity/`](../data/evaluations/fidelity/README.md), while the
current-floor Google replication is recorded in
[`module-internals.md`](module-internals.md#google-boundary-replication-2026-09-15).
A global Z-Image Turbo prototype preserved text substantially better on the
no-face carriers but lost face identity, so it is not a universal replacement
and is not a supported profile. Its mflux arm is the only measured native Apple
Silicon image-regeneration path; it ran on an M5 with 32 GB but took 301-380
seconds per image. The Google no-face outputs at 0.40 visibly redraw scene and
object details despite better OCR metrics, so absence of faces is not a
sufficient safety gate. The mflux result proves technical feasibility rather
than a usable fallback; it still lacks one Google boundary, a lower safe
operating point, and broad content-fidelity validation. Automatic text
restorers also remain research-only:
fresh-font and silhouette variants visibly changed typography. The higher-fidelity
`vae-glyphs` route is available only as an experimental opt-in with verified strings
and line geometry. It builds its donor internally but still requires an independently
clean global anchor. Automatic OCR and line-box proposals are not reliable enough to
remove those requirements, and exact oracle results do not establish a general mask,
seed, runtime, or provider operating range. Qwen-Image-2.0 is hosted-only. Qwen-Image-2.1 (issue #111) has open weights and
is available as the opt-in `--pipeline qwen21-zimage` profile:
although its Diffusers wrapper exposes `image=` only as reference conditioning from
pure noise, DiffSynth's `QwenImagePipeline` supports partial-noise img2img with
`alibaba-pai/Qwen-Image-2.1-Fun-Controlnet-Union` Canny as well as two-phase
`edit_image` reference switching, and `madebyollin/texture-fix-vae-for-qwen-image-2.1`
reduces its 64-channel 16x RGBA VAE's face and text distortion. On the seven tracked
evaluation carriers, unfused four-step Canny cleared the zero-face OpenAI SynthID
posters at `0.10` with better poster OCR and PSNR than `qwen-zimage`, while pairing it
with the shared `Z-Image-Turbo` face stage in `qwen21-zimage` recovered face identity
(`0.874` ArcFace cosine, `0.043` face LPIPS, `0.175` whole-image LPIPS on the 18-face
Google portrait grid at `0.35`, and `0.863` cosine on the 9-face OpenAI portrait grid)
and cleared the 9-face OpenAI composite at `0.20` (later raised to `0.35`,
`QWEN21_ZIMAGE_OPENAI_STRENGTH = 0.35`, after a fresh 2.56:1 panoramic OpenAI
carrier remained detected through `0.30`).
Because `Qwen/Qwen-Image-2.1` is released under the non-commercial Qwen Research
License (`Qwen-Image-2512` and `Z-Image-Turbo` are Apache-2.0), `qwen21-zimage` is
restricted to non-commercial research, evaluation, and personal use and is never
selected by `--pipeline auto`
([engine research](chroma1-engine-research.md#qwen-image-21-as-a-global-stage-2026-10-29)).
Exact experiments, controls, and pass rates are kept in
[`text-protection-research.md`](text-protection-research.md) and the
[`fidelity` evaluation record](../data/evaluations/fidelity/README.md).

### There is no local SynthID pixel detector in the package

Google does not publish the proprietary SynthID payload decoder, and the
package does not ship one. Signed provenance is the supported route:
Google AI C2PA or current OpenAI C2PA with an explicit watermark action.
Provider verifiers and provenance APIs are development-only oracles, not
user-facing runtime features. Research on a periodic lattice expert is in
[synthid-detector-research.md](synthid-detector-research.md).

For important outputs:

1. preserve the original;
2. process a copy;
3. verify with the matching provider tool when available;
4. do not assume one provider's verifier covers another provider's payload.

Provider systems can change, so a result verified on one file, seed, or version
is not a permanent certification.

Meta Content Seal (Muse Image) is in the same family: no local decoder, presence
recognizable only through the XMP `trainedAlgorithmicMedia` companion tag while
that metadata survives, and removal verifiable only through the anonymous
`meta.ai/identification` oracle, which rate-limits by IP per day. The oracle's
negative is weaker than its positive: Reuters measured it missing 55% of cropped
Muse images, so treat a negative on a cropped or heavily edited file as
inconclusive rather than clean.

### Video SynthID removal is lossy and content-dependent

The `video invisible` command and `remove_video_invisible` API regenerate video
pixels through a VAE. The shipped `noise_std=0.15` profile is oracle-certified,
but Google does not publish a local decoder for arbitrary runtime outputs. A
quiet metadata scan, paired PSNR, and the temporal-residual metric are fidelity
measurements, not independent SynthID verdicts.

The control must use the same clip, frame rate, dimensions, and final codec as
the candidates. The separate `scripts/video_synthid_sweep.py` harness produces
that matched control. If the control is not detected by the matching provider
oracle, the experiment cannot attribute a quiet candidate to regeneration.

The 2026-07-29 two-clip calibration used Gemini's built-in content verifier:
both matched controls were SynthID-positive, the stronger candidate was
negative on both carriers, and a weaker candidate was negative on one. A
2026-07-30 adversarial follow-up incorrectly asked the ordinary chat model to
reinterpret the verifier while excluding every other input; its `UNAVAILABLE`
answer was not another detector run and does not invalidate the original
built-in results. The calibrated default remains content-dependent; a fresh
source-positive, output-negative pair is an optional audit for unusually
important files or after provider changes.

The 2026-07-31 full-clip check used the public eight-second Veo off-road sample.
The source was detected across the full clip, the complete product path at
`noise_std=0.10` remained detected, and `0.15` returned no SynthID detection.
The default was raised to `0.15`. At 512 px / 12 fps, the accepted candidate
measured 25.39 dB paired PSNR and a 1.058 motion-compensated temporal-residual
ratio. This is one carrier, not a universal guarantee; hashes and exact verdicts
are tracked in `data/evaluations/video-synthid-oracle.csv`.

### Native music provenance is not a compatible waveform decoder

Native Suno/Studio creation comments are unsigned metadata declarations.
C2PA credentials can additionally contain a fingerprint algorithm, but neither
signal supplies a compatible waveform-watermark receiver. The
[Suno Credentials service](https://suno.com/suno-credentials) checks C2PA;
a negative there does not certify watermark removal. Metadata-only cleaning
can preserve every decoded audio sample while removing these declarations.

The public Perth v1 model has cross-reacted with synthetic musical negatives
that never had a watermark embedded, and with plain, amplitude-modulated, and
swept sine tones. Its response on music does not identify
Suno's proprietary technology. The public AudioSeal detector cannot assess
stationary tonal audio such as pure tones, square or sawtooth waves, or fixed
chords: it reads some unmarked tones as marked. Those spans are excluded and
reported unverified, so a file that is only a tone has no AudioSeal verdict, and
a mark elsewhere in the file is still detected. A tonal span already unverified
in the source does not block verified removal of another mark, but the output
still reports `unverified`. After neural-codec resynthesis
(`combined` or `encodec`) a tone is no longer recognized as stationary, and the
detector can read it as a retained mark. Quiet sampled windows from AudioSeal, WavMark,
or SilentCipher do not certify an entire song or an unsupported provider.

### Audio and video tracks across standalone and unified commands

The `audio identify`, `audio metadata`, `audio invisible`, `audio all`, and `audio batch` commands provide named
public AudioSeal/WavMark/Perth v1/SilentCipher-44k checks (`--scheme auto` scans installed decoders) and spectral, neural-codec (with Mid/Side stereo EnCodec, and 44.1 kHz DAC and SNAC both defaulting `preserve_hf_hz=14000.0` on `>= 44.1 kHz` tracks; `auto` selects DAC when pre-strip metadata identifies ElevenLabs, Producer.ai, or Google SynthID),
or combined processing
into `.wav`, `.flac`, `.mp3`, `.m4a`, `.ogg`, `.oga`, `.opus`, `.aac`, or `.mka`, while `video audio` (all watermarked tracks by default, or repeatable `--stream N`), `video invisible`, and `video all --invisible` clean audio tracks inside video containers.
Standalone audio commands write `.wav`, `.flac`, `.mp3`, `.m4a`, `.ogg`, `.oga`, `.opus`, `.aac`, or `.mka` outputs. The fixed spectral profile changes audible content and fails
on the calibrated tone-stack carrier. Verification is limited to the pinned
compatible decoders, and bounded whole-clip checks can remain unverified.
WavMark also checks the published OpenVoice default message at fixed native
offsets; custom messages and shifted/resampled framing remain outside that
receiver. Its signature correlation does not identify a provider.
`silentcipher` uses only the pinned 44.1 kHz model, including for 16 kHz input.
Missing requested decoders cannot become negative results. A negative public
model check does not certify a production provider or complete payload erasure.
See [audio coverage](audio-video-removal.md) before interpreting a result.

The `seedance` video profile is available through the common invisible/all/batch pipeline and the standalone
`remove_video_seedance` API. It accepts SDR 8-bit and 10-bit HEVC/HDR (`yuv420p10le`, `BT.709`/`BT.2020`, `PQ`/`HLG`) in `.mp4`, `.mov`, `.m4v`, `.mkv`, `.webm`, `.avi`, or `.flv` with even dimensions and preserves
the native bit depth, color tags, frame clock, and geometry. Its two encoding modes reproduce the label-free `forest` and held-out `bottle`
experiments in [the study](seedance-video-study.md), where CapCut detected
matched controls and did not detect processed outputs. Newer BytePlus Dreamina
Seedance 2.5 exports can retain a pixel signal after a C2PA strip.
The [native-video study](non-synthid-video.md#native-meta-and-bytedance-video-checks)
records outcomes for the adaptive Seedance and Meta recipes. These results are
scene-dependent, and
there is no runtime CapCut detector or external upload. Visible labels must
be handled before this pixel stage. Temporary guide/master videos need disk
space, although pixel processing uses bounded batches. Both `all` and `video all`/`video invisible` default to `--profile auto` (`profile="auto"`), routing ByteDance/Seedance clips automatically. The `wan21-synthid` and `wan21-seedance` 3D diffusion
profiles (`remove_video_wan`) run on an Ampere-or-newer BF16 NVIDIA
CUDA GPU (`>= 8 GiB` VRAM under `--profile auto`) or Apple Silicon MPS
(`>= 16 GiB` unified memory under `--profile auto`, using FP16 `256/192` tiled
VAE, 1024-token query-chunked attention, and `17`-frame / `5`-frame overlap
windows), and accept SDR 8-bit or 10-bit HDR (`yuv420p10le`/`yuv422p10le`/`yuv444p10le`, `BT.2020`, `PQ`/`HLG`) across all 7 containers (`.mp4`, `.mov`, `.m4v`, `.mkv`, `.webm`, `.avi`, `.flv`), using 1080p-guided high-frequency texture restoration above `1920x1080` and CIE Lab low-frequency color anchoring on all outputs. They stream clips longer than `193` frames on CUDA (`chunk_frames=193`, `overlap_frames=17`) or `17` frames on MPS (`chunk_frames=17`, `overlap_frames=5`) across `4k+1`
3D causal windows with raised-cosine
temporal crossfades directly to the encoder, have oracle evidence from NVIDIA
H100 and Apple Silicon MPS at `1280x720`, and likewise perform no runtime detector
verification.

Google's Gemini verifier scores audio and visual tracks separately on Veo and Gemini videos. By default (`include_audio_invisible="auto"`), SynthID video paths (`remove_video_invisible`, `remove_video_all(..., include_invisible=True)`, and `remove_video_batch(..., include_invisible=True)`, plus CLI `video invisible`, `video all --invisible`, `video batch --invisible`, and `all`) automatically clean audio tracks of clips with Google evidence or an explicit SynthID profile via the oracle-certified 44.1 kHz 3-codebook DAC profile (`preserve_hf_hz=14000.0` on `>= 44.1 kHz`) whenever `remove-ai-watermarks[video,diffusion]` (which includes `scipy` and `transformers`) is installed. Passing `--no-audio-invisible` (`include_audio_invisible=False`), running visible/metadata-only modes without `--audio-invisible`, or running Seedance profiles without `--audio-vendor` copies non-public audio bitstreams unchanged.

Frozen oracle checks on Veo, Gemini Omni Flash, and Producer.ai carriers (`higgsfield-veo-3-1-lite.mp4`, `google-gemini-omni-flash-api.mp4`, standalone `.mp3` extracted from `data/fixtures/visible/veo/provider-original.mp4`, full-AV `track=both` 2D `synthid` + 44.1 kHz DAC MP4 runs, and full-length standalone Google and Producer.ai songs) confirmed positive SynthID verdicts on the untouched/C2PA-stripped controls and explicit `not_detected` verdicts after 44.1 kHz 3-codebook DAC resynthesis (`data/evaluations/audio-synthid-oracle.csv`, `data/evaluations/video-synthid-oracle.csv`, `data/evaluations/video-wan-oracle.csv`). No local SynthID audio decoder exists, so local `watermark_status` remains `unverified` (`stream_action="processed"`) unless a public watermark was also detected. Since 2026 Producer.ai, OpenAI (ChatGPT and API audio), and ElevenLabs also embed SynthID or proprietary waveform marks in generated audio, Microsoft lists provenance for Azure speech and GPT audio models, and Suno embeds audio watermarks/fingerprints; when metadata was stripped on non-SynthID video profiles (such as Seedance or visible-only runs) carrying third-party AI voice-over or music, pass `--audio-invisible --audio-vendor <vendor>` explicitly.

The public video results make the audio disposition explicit:
`visual_invisible_action` records whether video pixels were regenerated, while
the nested `audio` status reports `processed`, `copied_if_present`, or `absent` alongside `watermark_status` (`unverified`, `not_detected`, or `detected`). CLI output
uses the same terms.

A local matched-oracle study has now measured the boundary concretely:
[Audio provenance experiment](audio-provenance-experiment.md) embeds AudioSeal
into synthetic carriers, runs the visible video-cleaning path, and shows the
audio packets byte-identical and the watermark verdict invariant across
cleaning, while additive noise on the audio path is the effective lever. The
[Perth and PixelSeal benchmark study](benchmark-kernel.md#perth-and-pixelseal-local-oracle-study)
independently repeats the pass-through check with Resemble Perth: all 24 visual
frames are cleaned, the marked AAC packets remain byte-identical, and Perth's
score stays 1.0. The boundary above still stands for provider marks: this tool
still does not decode them, and a `copied_if_present` audio track remains
`unverified` in runtime output.

The shipped engine streams sampled frames in bounded batches, computes its
fidelity metrics incrementally, and pipes regenerated pixels directly to
ffmpeg. Its frame and latent memory is therefore bounded by `--batch-size`
rather than clip duration. Runtime still grows linearly with duration, and the
separate multi-candidate research sweep deliberately retains its short sampled
prefix so it can reuse identical latents across candidate strengths.

The reported `psnr_db` is measured against the already-resized frame and before
the H.264 encode, so it excludes the downscale, the frame decimation, and the
encoder. It measures the VAE round trip plus latent noise at the working geometry.
[`video-synthid-quality-research.md`](video-synthid-quality-research.md) records
what the manifest rows constrain, what a higher-resolution or higher-frame-rate
profile would need in order to be certified, and the audio-track question this
path has not yet answered.

### Strength is content and seed dependent

The profiles resolve an unset strength differently, because different things
were measured for each.

`qwen-zimage` reads unknown content from the resolution-adaptive denoise curve.
Measured provider cohorts instead take flat operating points: OpenAI `0.15625`,
Google `0.35`, and Microsoft InvisMark `0.15`. OpenAI and Microsoft add one full
observed cross-source boundary spread to the worst clean source. OpenAI's eight-source
cohort spans first-clean boundaries from `0.03125` to `0.09375`, giving `0.15625`;
the face and no-face halves each span `0.05`, so there is no face split. Microsoft's three
first-clean boundaries were `0.04125`, `0.055`, and `0.095`, giving `0.14875` before
rounding up. Google's source-fresh candidate cleared three independent CJK carrier
types after the original content matrix found CJK and Cyrillic to be the limiting
strata. The small corpora make these operating points, not universal thresholds.

With fidelity disabled, `qwen21-zimage` uses the same resolution-adaptive unknown curve and Google (`0.35`),
Microsoft (`0.15`), and Meta (`0.10`) cohorts as `qwen-zimage`, and sets OpenAI to
`0.35` (`QWEN21_ZIMAGE_OPENAI_STRENGTH = 0.35`): because `Qwen-Image-2.1` +
`texture-fix-vae` preserves ~3.9 dB higher background fidelity than `Qwen-Image-2512`
at `0.15625`, the nine-face OpenAI carrier (`10_31_08 AM`, 46.2% face box coverage)
remained detected after source-cropped `Z-Image` face compositing at `0.15625` and
cleared at `0.20`, while a 2026-12-24 six-carrier fresh OpenAI check cleared five
vertical/portrait carriers at `0.20` but required `0.35` (detected through `0.30`)
on a high-contrast `2005x784` panoramic carrier both with fidelity disabled and
with active LPIPS-gated alignment.

By default, `qwen21-zimage` adds bounded geometry and optional caller-qualified
flat-text contours to Qwen-2.1. It uses
`QWEN21_FIDELITY_GOOGLE_STRENGTH` for Google and otherwise retains the Qwen-2.1
strength policy. Unsupported paths retain the legacy recipe and operating point.
The source-error and LPIPS guards measure fidelity, not semantic text accuracy
or watermark absence. Source-derived geometry can still carry a provider signal;
an oracle verdict belongs only to the exact submitted artifact and surface.
One Google Cyrillic-sign output remained indeterminate in the Gemini Web checks;
that outcome is not watermark clearance.
See [the profile contract](cli.md#fidelity-profile).

`sdxl-zimage` reads it from the C2PA issuer, on a flat ladder:

- OpenAI: `0.15`;
- Google: `0.50`;
- unknown: `0.50`, following the stricter of the two.

An SDXL global pass needs more denoise than Qwen at the same fidelity, and the
values are flat rather than a curve because flat values are what was measured: each
verdict came from a fixed strength at one size, and no size dependence has been
established for that stage.

`chroma-zimage` also reads a flat ladder from the provenance cohort, measured
2026-08-29/30 across the four vendor oracles (full record:
[`chroma1-engine-research.md`](chroma1-engine-research.md)):

- OpenAI: `0.20`. Two withheld carriers expanded the Chroma first-clean boundary
  to `0.10625` and `0.1375`; adding the face-bearing cohort spread to the worst
  boundary gives `0.20`, verified clean three times on both. Qwen cleared those
  two at its then-current `0.07675`; its later n=8 calibration set `0.15625`;
- Microsoft InvisMark: `0.125` (below qwen's `0.15`);
- Google: `0.50`. A source-fresh CJK carrier remained detected at `0.40` and
  cleared at `0.50`; that candidate then cleared independent busy-scene,
  flat-text, and face-plus-text carriers. The old YuNet-only `0.125` face arm
  was removed because face detection cannot distinguish easy face-only images
  from harder face-plus-text content;
- Meta Content Seal: `0.17` (above qwen's `0.1`);
- unknown: `0.50`, following the strictest measured cohort.

An explicit `--strength` overrides all named models. The defaults are operating points,
not universal guarantees. Near a removal threshold, different content or a
different random seed may change the verifier result, which is why the profiles
are certified at a fixed seed. The live resolver is
[`watermark_profiles.py`](../src/remove_ai_watermarks/_internal/watermark_profiles.py).

### Pipelines have different quality tradeoffs

| Pipeline | Main limit |
| --- | --- |
| `qwen-zimage` | CUDA only, large model stack, and limited broad certification across seeds and content. |
| `qwen21-zimage` | CUDA only, non-commercial Qwen Research License (research and personal use only; not for commercial use), and an OpenAI floor of `0.20` on multi-face composites. |
| `sdxl-zimage` | CUDA only. Its strength ladder is flat per vendor, not a resolution curve, because flat values are what was measured. |
| `chroma-zimage` | CUDA only. Higher Google and Meta floors than qwen; no safe content-adaptive Google arm exists yet. |
| `auto` | CUDA only. Routes Google to sdxl-zimage, Microsoft to chroma-zimage, and everything else to qwen-zimage. |

Only manually verified `vae-glyphs` is an optional production stage, and it is
experimental rather than a default.
OCR plus LaMa recovered literal poster text but changed fonts and worsened whole-image
fidelity. Restricting it to OCR-mismatched lines improved the tradeoff but still
left a local shadow on one poster. The published AnyText2 SD1.5 checkpoint
substituted Chinese characters and increased CER on the sign fixture. AnyText2XL
is not published, and the released wrapper truncates individual text lines after
20 characters.

The `controlnet`, `sdxl`, `qwen` and `default` profiles were removed, not aliased
onward: a retired name is rejected at parse time rather than routed into a profile
the caller never chose. There is no `--model`, `--steps`, `--guidance-scale`,
`--device` or `--auto` option either; each profile pins its model stack, its
per-stage schedule, CFG 1.0 and CUDA.

## Resolution and memory

### Small images are processed at their native size

There is no minimum-resolution floor. It existed to enlarge small inputs toward
SDXL's ~1024 training resolution and was removed with the standalone SDXL and
ControlNet profiles, which never applied it anyway. The surviving `sdxl-zimage`
is a different profile and is unaffected. All three surviving profiles run at native geometry, so a
small input is neither enlarged before diffusion nor restored afterward.

`--max-resolution` still caps very large inputs, and only ever scales down.

### Large images stay at native resolution unless capped

`--max-resolution 0` means no explicit downscale cap. A positive value caps the
long side before diffusion and restores the result afterward. This reduces
memory use but introduces a downscale and upscale round trip.

`--tile` preserves the input dimensions while running the diffusion stage in
overlapping tiles. It avoids the explicit downscale, but it is not pixel
lossless: each tile is independently regenerated. With `qwen-zimage` and
`qwen21-zimage`, only the global Qwen stage is tiled; the face stage runs after
tile blending.

### CPU offload trades speed for VRAM

`--cpu-offload` forces the shared face stack out of automatic device residency on
every profile, streaming weights instead of pinning them. It reduces CUDA memory
pressure at the cost of speed.

It reaches the global stack of `qwen-zimage`, `qwen21-zimage`, and `sdxl-zimage`.
That stack is each profile's own, and `chroma-zimage` loads its stack with a plain `.to(device)`.
On a card below the face-stage residency floor, where the face stack was already
offloading, the flag changes nothing at all for that profile: the run behaves as
if it were absent. The library says so on the way past, as a warning ahead of the
model load.

`sdxl-zimage` streams its global stack without being asked on a card below
`RESIDENT_SDXL_GLOBAL_MIN_VRAM_GIB` (12 GiB). Its UNet and Canny ControlNet run
together on every step, so the stack does not fit an 8 GiB card even with
model-level offload. A resident load there does not always fail loudly: under
the Windows display driver, including WSL2, CUDA can spill the overflow into
shared system memory, and the run goes on at a fraction of the speed instead of
raising an out-of-memory error.

Residency is otherwise chosen from the card's total VRAM. On a card large enough
to hold a stack, offloading is pure waste: DiffSynth drops weights to the meta
device and re-reads every parameter from disk on each stage transition.

### There is no CPU or MPS fallback

Invisible-watermark removal refuses any device but CUDA at construction. There is
no MPS out-of-memory fallback that continues on CPU, and no lighter profile to
drop to: all three profiles need an NVIDIA GPU.

When a run does not fit, the levers are `--tile` (native geometry, tiled
diffusion), `--max-resolution` (an explicit downscale), and `--cpu-offload`.
Memory needs depend on the profile, input size, dtype, and card.

## Metadata and formats

### Identification never resolves anything over the network

C2PA soft bindings can be resolved to manifests through vendor endpoints
(the registry carries eight of them), and querying one always tells the
vendor that someone is inspecting the specific content - directly through
the asset digest for fingerprint lookups, through the watermark payload for
payload-based ones. This tool deliberately has no resolution mode, tier, or
opt-in: identification reports only locally decoded evidence, and the
watermark decoders in this repository run offline against pinned weights.
The contracts, the privacy gradient, and the reasoning are recorded in
[the resolution research](c2pa-resolution-research.md).

### Missing metadata does not mean clean

Screenshots, social platforms, and re-encoding can remove metadata while a
pixel watermark remains. `identify` therefore reports unknown rather than
clean when no supported signal is found. Aggregators strip it too: Higgsfield
serves Google and xAI outputs without their C2PA, and its Soul v1, Soul Cinema
and Wan 2.2 downloads carry no signal at all (2026-09-24).

### GIF, TIFF, and DNG metadata

GIF metadata removal walks the file's blocks and drops comment and application
extensions (XMP, C2PA) while copying every frame, palette and LZW stream
verbatim; the looping extension and, with standard metadata kept, the ICC
profile survive. Classic 32-bit TIFF and DNG containers (both little-endian
`II*\x00` and big-endian `MM\x00*`) use an in-place lossless IFD editor that
prunes AI provenance tags (XMP, IPTC, Photoshop blocks, AI Software/Description,
Exif UserComment) across all pages, `SubIFDs`, and `ExifIFD` without shifting
any pixel strip, tile, or RAW offset; multi-page chains, bit depth, RAW CFA
data, and non-AI camera EXIF/ICC profiles survive verbatim. BigTIFF
(`II+\x00`/`MM\x00+`) and corrupt/unwalkable TIFF files are refused with an
error.

### JPEG XL is metadata only

The metadata path recognizes JPEG XL containers, but the visible and diffusion
image paths do not list `.jxl` as a supported pixel format because the package
does not include a JPEG XL pixel decoder.

### HEIC, HEIF, and AVIF pixel decoding uses an optional Pillow fallback

OpenCV does not decode these formats in the project. `image_io.imread` falls
back to Pillow with `pillow-heif` when the `heif` extra is installed alongside
a pixel feature. The
default metadata path scans these containers without that plugin. A corrupt or
truncated file may still fail to decode. A camera-style AVIF's EXIF
orientation is exposed by this plugin neither through `getexif()` nor
`info["original_orientation"]`, so the display-tag carry cannot re-declare it
(HEIC can; see the display-tags contract in
[`module-internals.md`](module-internals.md)).

### Some metadata removal requires ffmpeg

WebM, Matroska, MP3, WAV, FLAC, OGG, Opus, and AAC container metadata is stripped
through FFmpeg with stream copying. The `video` extra supplies FFmpeg and
ffprobe automatically on the [supported platforms](installation.md#video-processing).
Base installations need a system FFmpeg for this path. The operation fails if
no tool is available or the tool cannot parse the input.

### Video pixel removal is provider-specific

The `video metadata` command and high level video API inspect and strip
supported AI provenance metadata without transcoding streams.

`video visible` and `remove_video_visible` additionally support the moving
Sora 2 mascot with or without its wordmark, the current Veo four-point diamond, the legacy
`Veo` text, the top-left Dreamina rounded `AI` badge, the Seedance boxed `AI` label, the fixed Doubao `豆包AI生成`
label, the fixed `Dola AI` text, the Hailuo AI
MINIMAX/Hailuo AI composite label, the Vidu Q3 wordmark, the Alibaba Wan corner mark, and the bottom-right Kling AI `KLING AI` or
`KlingAI` label with its version suffix (`video erase` / `remove_video_region` handles user-specified `(x, y, w, h)` regions). Detection requires a recurring visual
candidate across adjacent frames. Fixed-mark candidates must remain anchored rather than
drifting with a scene object. Kling AI also requires a bright low-saturation
candidate near the expected frame edge. Provider provenance can recover
low-contrast runs only after visual evidence exists for the marks that define a
provenance prior, so metadata alone does not erase a clean API export.
The default auto-router evaluates all detectors in one decode pass but does not
rank their raw confidence values. Those scores are provider-specific and known
to cross-match in some layouts, so the router applies the independent temporal
policies and selects the first stable result in specificity order. Use an
explicit mark when the provider is already known. One narrow exception resolves
a Sora/Veo cross-match in favor of a stable Veo diamond when valid Google
AI-video provenance corroborates it, Sora provenance does not, and either the
regions overlap or Veo spans the full clip while Sora does not.
When Veo has no stable visual run, this exception does not suppress Sora.
Mascot-only Sora candidates therefore also require a complete-shape match:
the edge-only template previously accepted scene texture on a Google-signed
clip and reappeared after Veo removal stripped the Google provenance. The
measured clips now scan without that false Sora mark, but unmeasured scenes
can still cross-match. Check the pixels before selecting an explicit mark.
Historical Sora Turbo exports use a small OpenAI swirl in the corner rather
than the moving Sora 2 mascot design; that earlier variant is not
detected by the `sora` video mark. Hailuo AI and Kling AI coverage is specific to the
verified lower-edge layouts; a new provider layout needs a separate calibrated
silhouette. Other provider video labels are not supported yet. The `vidu`
video mark and the `wan` image mark are each calibrated on one real export, so
their gates are provisional: other resolutions, layouts, or a Wan video label
may be missed. The Kling detector still scores the Vidu wordmark; `vidu` comes
first in the selection order. A C2PA manifest from another vendor that claims AI
generation vetoes any video mark, and a TC260 label naming a non-Kling producer
also vetoes a Kling match: the Kling detector scored 0.61 on wood texture in a
Veo 3.1 Lite clip, against 0.63 on a real Kling original, and the Sora detector
scored 0.61-0.67 on steam in a Gemini Omni clip. Without such provenance, those
false positives remain. Two wood-grain false positives whose provenance matched the mark are
closed by shape and color rather than provenance: a Kling swirl candidate must
reach the bottom-right edge like the wordmark, and a Hailuo candidate must hold
white label pixels (Higgsfield Cinema Studio v2 and Hailuo 2.3, 2026-09-25).
A Kling run must also keep its box within 0.95 IoU of the run's first frame,
because the per-frame Kling score does not separate texture from the label (a
Genjutsu clip's wood grain drifted a few pixels while a real overlay never
moves).
A label shown only on the opening frames, as China's labeling rules allow, is
filled for at most `min_stable_frames` beyond its last detected frame. Google video
SynthID has an oracle-certified VAE removal path (`synthid`) and 3D `Wan 2.1` path (`wan21-synthid`). Seedance has the `seedance` and `wan21-seedance` pixel recipes described above, with matched-control CapCut evidence.
Other proprietary invisible video watermarks have no registered attack.

Visible removal transcodes the video stream and copies the complete audio
stream without shortening an audio tail. Completed visible and invisible
encodes are published atomically, so an encode failure preserves an existing
output. Visible removal now applies a guarded motion-compensated blend after
the per-frame fill. It uses adjacent optical flow only when the warped prior
mask covers the current mask and a source-context ring agrees; scene cuts and
disjoint marks keep the independent fill. This reduces measured paired
temporal error, but it is not a generative video-inpainting model and cannot
recover structure that no frame exposes. OpenCV can still leave a visible
smear where the mark overlaps a hard edge or structured texture. MI-GAN
improves difficult individual frames and is the practical learned CPU tier.
LaMa remains an offline quality option: a full real sequence confirmed its
multi-GB memory use and CPU throughput unsuitable for an online worker. The Veo diamond
uses a shape mask to limit damage outside the symbol. Seedance fills the full
localized box because a synthetic outline mask left part of the real
translucent border visible in an end-to-end check. OpenCV may therefore soften
texture inside that small box; use MI-GAN or LaMa when reconstruction quality
matters. Relative variable-frame timestamps are preserved through a timestamped
NUT bridge. A non-zero absolute video start PTS and the corresponding copied
audio offset are preserved through ffmpeg timestamp passthrough.
The encoder is source-aware for common 8-bit inputs: it probes and preserves
supported chroma sampling, recognized color metadata, encoder time base, and
MP4/MOV track timescale instead of accepting ffmpeg's implicit `yuv444p`
raw-BGR output. 10-bit `yuv420p10le`, `yuv422p10le`, and `yuv444p10le`
sources, HDR transfers included, are decoded as 16-bit BGR through ffmpeg and
re-encoded at the same depth with libx265 (VP9 profile 2 for WebM) and their
BT.2020/PQ/HLG color tags across `video visible` (including stationary-matte
alpha precalibration), `video invisible`, `Wan 2.1`, and single-pass
`remove_video_all`. Other high-bit-depth inputs (12-bit, for example) are
rejected before encoding rather than silently falling back to `yuv420p`. The synthetic
Sora/OpenCV full-clip CI gate covers complete removal, untouched-region PSNR,
frame count, frame rate, duration, copied-audio identity, source stream
properties, paired temporal deltas against an independently encoded
frame-local baseline inside the filled region, and metadata
stripping through real ffmpeg. A second synthetic VFR clip verifies all display
timestamps to the source time-base tick, including a non-zero source start,
and checks both video and audio stream offsets. A separate constant-rate case
guards the non-zero-start routing independently of VFR detection. A local
full-sequence audit over all six providers passed both OpenCV and MI-GAN for
complete-frame removal, quiet second detection, stream starts, duration, and
copied audio. A full LaMa sequence passed the same checks but established that
the backend belongs in the offline tier on CPU. These bounded local checks are
still not universal evidence for every provider layout or source.

Native TC260 metadata in MP4/MOV is supported at its normative
`moov.udta.meta.keys/ilst` placement, including non-faststart files whose
`moov` follows a large media payload. MKV/WebM is supported at the normative
`Segment.Tags.Tag.SimpleTag` placement and uses ffmpeg for stream-copy removal.
AVI is supported at `LIST/INFO/AIGC`, and FLV at
`script.onMetaData.AIGC`; both use ffmpeg stream-copy removal. Stock ffmpeg can
write and strip the FLV form, but writing the nonstandard AVI child for fixture
generation requires dedicated muxer support, so the AVI reader is verified
against an exact synthetic RIFF structure.

MP4/MOV/M4V and HEIF/AVIF/JPEG-XL ISOBMFF metadata removal stream-copies the
container in bounded chunks, keeps every box size, ``iloc`` item offset, and
media offset fixed, and publishes atomically. The large-`mdat` regressions
reject a full-source `read_bytes()` call and verify that the encoded payload is
byte-identical.

### Metadata transformation is fail safe

`remove_ai_metadata` may copy an undecodable file through unchanged instead of
raising. User facing callers must use `strip_and_verify` and inspect its
surviving marker mapping before reporting success. `strip_and_verify` recovers
when `image_io` can still decode the raster by normalizing the container and
checking again. A truly undecodable file raises `ValueError` before anything is
written (since 2026-10-18; it used to be copied through with its surviving
markers). The CLI uses this verified path.

### Sixteen bit PNG metadata stripping

Sixteen bit PNG metadata stripping uses `_strip_png_metadata_lossless`, which
preserves the coded pixel chunks and bit depth. Decoder-based normalization
of malformed files can still reduce precision. Pixel editing and inpainting
have separate precision limits; lossless metadata stripping does not extend
those pixel-processing contracts.

## Detection extras

The `detect` extra decodes an open DWT-DCT watermark used in some Stable
Diffusion, SDXL, and FLUX workflows. That decoder is sensitive to the carrier
and transformations. A negative result is not a universal negative.

The `trustmark` extra adds Adobe TrustMark decoding. The implementation retains
an additional JPEG re-encode gate and requires the binary payload and schema to
remain identical because isolated decoder hits can otherwise be content noise.
It accepts schemas 0-2 across Variants P, Q, and C (`identify` scans Variant P
by default and adds Variant Q or C when C2PA declares `com.adobe.trustmark.Q` or
`com.adobe.trustmark.C`, while direct API callers can pass
`variant="P" | "Q" | "C"` to `detect_trustmark` and `remove_trustmark`), and
schema 3 is rejected at the measured precision threshold. The extra requires
`trustmark>=0.9.2`, which supports NumPy 2 and Python 3.13-3.14. The current TrustMark dependency line resolves
`lightning` and `pytorch-lightning` 2.6.6, which contain the published fixes
for their checkpoint-loading advisories. The calibration history is in
[module internals](module-internals.md#metadata-and-provenance).

A generic metadata-free AI-generated-image classifier is not shipped. It is a
separate open research task from provenance detection: the current Model 1
result is AI-versus-camera and still confuses some conventional graphics, CGI,
product cutouts, and scans with generation. The OpenAI/Gemini source finder is
narrower again and cannot substitute for the general classifier. The shipped
product identifies concrete local provenance signals instead of presenting
either research classifier as a supported verdict.

Frozen transfers of Community Forensics, SPAI, SAFE, RINE, Nonescape Mini,
Dual Data Alignment, PGC, and DGS-Net did not close this gap at the required low
false-positive rate. DDA supplies a complementary representation but its
independent errors make simple hybrids worse. PGC SD1.4 is strong on OpenAI,
but its published output and the useful global/residual ablations misclassify
most or all of the Kodak scan set; removing that branch removes the OpenAI
gain. DGS-Net is weak at the same operating point and also adds independent
photo errors. A source-disjoint public-domain museum audit confirmed a separate
human-art failure: Model 1 called 355/1,050 drawings, prints, manuscripts,
paintings, textiles, and studio-object or historical-photo rows AI-generated.
Its error was 0/150 on the historical-photo control, so ordinary camera accuracy
does not bound accuracy on other human-created visual media. A domain veto
removed the museum errors in development but failed the existing AI-test and
fresh-photo core. A second source-disjoint modern-negative audit measured the
commercial cells: across 421 date-clean Unsplash and CC-licensed Flickr images,
Model 1 accepted 16.4% as AI, concentrated in logo/graphic design (38.3%),
retouched fashion photography (34.1% on the Unsplash cell; 2/40 on the Flickr
replication), and product cutouts (16.0%), while composites
stayed clean at 0/50 and long exposure near clean at 11/146 after a
two-part contamination control (a 0/450 provenance-metadata scan and a
pre-2022-08 date bound that dropped 29 rows, correcting one contaminated
Flickr fashion cell). The failure pattern therefore spans both historical art
and modern stylized graphics, not photographic exposure technique. A
source-disjoint linear veto fit on the date-clean modern cells was then
rejected one gate earlier: no searched operating point repaired even one
modern dev error without dropping below the frozen EvalGEN and FLUX floors,
because modern human graphics and AI generations overlap almost one-to-one in
the frozen CLIP embedding, at roughly 1.3 to 1.5 AI positives lost per negative
repaired. Model 1 also lacks a time/device-disjoint negative contract
for modern computational photography. The measured public protocol, GitHub
survey, and rejected fusions are recorded in
[AI-generated image classifier research](ai-generated-image-classifiers.md#general-ai-classifier-github-sweep-2026-08-25).

## Output and traceability

Removing file-local signals does not remove:

- provider account history;
- server side copies or provenance stores;
- perceptual fingerprints;
- evidence that an image passed through a removal pipeline;
- legal disclosure duties.

See [scope, safety, and legal notes](legal-and-safety.md).

## Public video messages

`video message` requires the independently known encoder message (or uses `video message detect` for blind public-model presence). It does not
detect arbitrary unknown watermarks or identify AI origin. A complete negative
means that this target fell below the project receiver threshold under pinned
public weights; it does not establish complete erasure or provider compatibility.
The processing route accepts one video stream (CFR, VFR, or non-zero start PTS)
with optional audio and MP4/MOV/M4V/MKV/WebM output. It downsamples and can
alter texture and motion visibly.
Read delivered-file quality and before/after evidence. Audio marks remain outside
its checks. See the [command contract](cli.md#public-model-video-messages).
