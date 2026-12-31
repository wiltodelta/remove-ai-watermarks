---
paths:
  - "src/**/*.py"
  - "tests/**/*.py"
  - "scripts/**/*.py"
  - "skills/**"
  - "pyproject.toml"
  - "uv.lock"
  - "maintain.sh"
  - ".github/workflows/*.yml"
  - "README.md"
  - "docs/cli.md"
  - "docs/python-api.md"
  - "docs/provider-oracles.md"
  - "data/fixtures/visible/**"
  - "data/evaluations/**"
description: Command contracts, provider-oracle limits, local gate, typing boundaries, model-adjacent and seam tests, the docs-coverage seam, detection and video-path proof, and why cloud GPU harnesses stay out of scripts/.
---

# Development invariants

## Command contracts

Every single-image command declares `source` with `dir_okay=False`; `batch` declares its directory with `file_okay=False`. Keep `tests/test_cli_robustness.py::TestDirectoryInputIsRejected` as the regression guard.

Exit-code and no-signal behavior is a public contract; read the command-line section of [`../../docs/module-internals.md`](../../docs/module-internals.md) before changing it. The dev `.venv` always carries the pixel stack, so it cannot show what the default install does. Check a no-signal or fail-closed change in a throwaway venv outside the repository: `d=$(mktemp -d) && uv venv "$d" && VIRTUAL_ENV="$d" uv pip install . && "$d/bin/remove-ai-watermarks" ...`.

`tests/test_agent_skill.py` compares the skill's prose against the live Click tree (`_documented` stops at the first `.` after a list header such as `Audio vendor cohorts:`, so put `(since CLI X.Y.Z)` notes in the following sentence). Raise `MIN_CLI_VERSION` in `skills/remove-ai-watermarks/scripts/probe.py` whenever a reference names a command, flag or value the previous release lacked.

Do not add an option whose only outcome is an error. Model id, step count and CFG are fixed by the profile, so none is a parameter of the CLI, `InvisibleEngine`, or `WatermarkRemover`; if a value cannot vary, delete the knob rather than validating it.

`device` is the deliberate exception: a library parameter (`None`/`"auto"` detect, `"cuda"` pins without detecting, anything else raises at construction), absent from the image-path CLI, and a `--device` flag (cuda, mps, cpu) on `video invisible`, `video all`, `video batch`, and `video message remove`. `test_device_exists_exactly_where_the_skill_says_it_does` pins that split; do not delete the video flag.

Install hints name the extra that actually makes the command work (`qwen-zimage`, not `diffusion`) and print the command shell-quoted.

## Provider oracles

Provider verification services and provenance APIs are development-only oracles. Keep their SDKs in the development extra and their adapters out of the installed CLI, top-level Python API, and runtime detection/removal pipelines.

The entry point is `scripts/provider_oracles.py`; workflow, slot schema, surface order and per-surface behavior live in [`docs/provider-oracles.md`](../../docs/provider-oracles.md). Read it before running or changing a provider check.

- Select each named slot explicitly from the gitignored `.oracle-slots.json` and snapshot it into a separate immutable batch manifest (`run-web` requires an explicit `ExecutionSlot` on every Playwright surface, anonymous surfaces included). Never commit the slot file.
- `check-openai`, `check-microsoft`, `check-elevenlabs`, `check-cartesia`, and `check-resemble` make one submission per call; `run-web` submits each unrecorded row of one prepared manifest once (`cartesia-web` runs under `--acknowledge-uploads` without an extra Terms flag and stops immediately as `refused` when Cloudflare Turnstile gates the form). After a refusal, quota response, transport error, or indeterminate verdict, record the exact response and continue with the next slot or surface as its own command, except when `gemini-web` reports an explicit modality-level video/audio quota refusal or an active modality quota-hold file (`status: "active"`) is on record: stop same-modality `gemini-web` account rotation while the hold remains active, keep frozen batches unsubmitted, and reuse exact prior upload-hash verdicts. Pass `--require-clean-media` when preparing clean-control or processed audio/video batches so residual AI metadata and visible marks are rejected and `stream_hashes` are recorded.
- Deviation from the global rules: do not ask for confirmation before the switch, because anyone doing the task holds standing permission to run the configured checks.
- Do not add new logins, unbounded retries, or address rotation inside one call; do not walk a prepared route list, and do not merge results from different sessions into one response.
- Bind every manual result to the exact sanitized upload hash and preserve the provider response verbatim. Keep each surface's verdict separate.
- Only `gemini-web`, plus the `synthid-web` and user-authorized `kling-web` sign-in fallbacks, may use the user's existing real Chrome; every other Web surface (`openai-web`, `microsoft-web`, `meta-web`, `cartesia-web`, `capcut-web`, `elevenlabs-web`, `inworld-web`, and initial `synthid-web` / `kling-web` probes) uses an isolated Playwright context that never attaches to or copies state from that browser. `synthid-web` and `kling-web` never start an automatic sign-in.
- Credentials never enter a manifest. OpenAI, ElevenLabs, Cartesia, and Resemble API keys are read only through a slot's named environment variable (`api_key_env`) or gitignored `.env`; proxy and VPN addresses come only from a slot's `egress` route through `claude-config`'s `bin/egress.py`, whose output is never logged; Microsoft resource keys are read into memory through authenticated Azure CLI from the resource identities in `.env`. API transports keep `trust_env=False` and take no `egress` (`check-resemble` also redacts any presigned URL query string from `httpx` logs and stored responses). When verifying bit-exact PCM invariance across `ffmpeg -c copy` metadata stripping on MP3, pass `-flags2 +skip_manual` so newly muxed Xing/LAME delay headers do not trim leading samples.

## Local gate

The full `maintain.sh` run outlasts the agent's 10-minute foreground shell cap: run it detached with its exit code written to a file and poll that file. Delete the previous exit-code file, which otherwise reads as a finished run, and start it as `nohup bash -c 'bash maintain.sh > "$LOG" 2>&1; echo $? > "$RC"' >/dev/null 2>&1 & disown`: a plain `( ... ) &` subshell dies with the shell command that started or polls it, and leaves no exit code. Stop a stray run by its own PID, never `pkill -f pytest`.

`tests/test_maintenance.py` checks clean, vulnerable, and broken scanner runs through the real shell entry point and pins the CI `security` job to the same scanner line with no `continue-on-error`. Do not revive the old text-matching bypass.

Boundary modules for cv2, Torch, and Diffusers may carry narrow per-file relaxations for unknown third-party types. Keep pure-logic files strict, preserve the local piexif stub, and fix real errors before widening a pragma.

From a worktree without its own `.venv`, `uv run` imports the package from the main checkout, where the editable install points. A script measuring a worktree's edit must assert `module.__file__` resolves inside that worktree (insert its `src` at `sys.path[0]` when it does not).

## Research harnesses and classifier training stay out of this repository

Keep any research script that needs a cloud GPU account outside this repository; `scripts/` carries no `modal` import, and `test_scripts_carry_no_cloud_gpu_harness` is the canary. Leave only the offline analysis step here, as `scripts/analyze_engine_selection_study.py` is. Do not mechanize the identifier half of the boundary audit in a tracked file: a tracked denylist publishes the strings it exists to keep out.

Classifier training scripts and local training caches/datasets live exclusively in the private `wiltodelta/raiw-classifier-training` repository (with `images/`, `data/`, `.npz`, `.joblib`, and `.pt` gitignored); this repository keeps only runtime inference (`source_classify.py`), its Hugging Face Hub publisher (`scripts/publish_source_classify_hf.py`), and the public leaderboard/arena synchronizer (`scripts/sync_ai_detector_leaderboard.py` and `docs/ai-image-detector-leaderboard/`).

## Visible-mark example gallery

Every registered mark carries a committed `data/fixtures/visible/<key>/example.png` (image marks) or `example.mp4` (video marks), regenerated by `scripts/render_visible_examples.py` and guarded by `tests/test_visible_examples.py`. When generation fails after a geometry or gate change, fix the generator and the engine together; never hand-edit the binaries.

Visible-mark content must distinguish the registry key, the provider's canonical product name (from the provider's official source, never an asset filename or OCR text), and the literal text rendered in the mark whenever those differ.

## Model-adjacent tests

Do not classify an entire module as untestable because its main path downloads a model, and use availability checks only for paths that actually load large models. Keep pure behavior covered without downloads, including:

- target-size selection in `test_invisible_engine.py`;
- unsharp and adaptive-polish helpers in `test_humanizer.py`;
- tiling geometry and blending in `test_tiling.py`;
- prompt-embedding cache keying, storage round-trip, and the cross-pipeline reuse that lets a stack load without its text encoder, in `test_qwen_zimage_pipeline.py`;
- the face stack's dtype in `test_qwen_zimage_pipeline.py`: a subclass that changes the pipeline dtype must not change an inherited stage's. When one profile inherits another's stage, guard the invariants that stage relies on;
- the source-export classifier in `test_source_classify.py` and `test_source_features_v4.py`: the Hub revision and artifact hash are immutable, `resolve_weights_path` fetches `config.json` before the `.npz` artifact and verifies SHA-256, the pickle-free `v3`/`v4`/`v5`/`v7`/`v8`/`v9`/`v10`/`v11` schemas, Regime-FiLM `SiLU` residual trunks, decoupled acceptance/attribution invariance, joint posterior confidence calibration, and exact `GELU` are validated, threshold mutation changes the real decision, and `identify` and `has_invisible_target` never import `remove_ai_watermarks.source_classify`;
- the `InvisibleOptions` defaults in `test_api.py`, compared field by field with the signature they mirror and without an exception table: a field that needs one belongs elsewhere.

Keep `test_every_field_arrives_at_the_engine_with_the_caller_s_value`, which sets every `InvisibleOptions` field off its default and asserts each value arrives; a defaults comparison does not replace it.

Guard every path a knob takes to the engine: `force` goes through `remove_all` and `remove_batch(mode="all")`, `controlnet_conditioning_scale` through `_run_invisible` and `_batch_engine`. The mode-parametrized guards are `TestRemoveBatchLibrary::test_force_reaches_the_scrub_gate_in_every_scrubbing_mode` and `TestBatchCommand::test_batch_controlnet_scale_flows_to_the_cached_engine`.

A verdict branch must be reachable with the dependency stack as shipped. No C2PA trust anchor list ships, so `signingCredential.trusted` never appears; `TestIdentifyRealSamples::test_no_committed_fixture_reports_a_trusted_signer` asserts that against the committed fixtures. Read a capability the stack does not have as a missing input, never as a negative finding.

## The docs are a seam

`tests/test_docs_cover_the_public_surface.py` reads the live Click tree and `InvisibleOptions` and requires every knob to be named in the user-facing pages. Group option spellings by the Click parameter, never by a `--no-` prefix: a pair such as `--strip-metadata/--keep-metadata` is documented by either spelling. The same module requires every link and image in `README.md` to use an absolute `https://` URL (`raw.githubusercontent.com` for repo images, `github.com/.../blob/main/` for repo files) whose target exists on disk, because PyPI renders `README.md` at `pypi.org/project/remove-ai-watermarks/` without rewriting relative paths.

## One measurement, one gate seam

A detector is split into a trust-level-blind scan and a verdict that applies the threshold, so `detect` and `detect_both` reach the same numbers by construction.

- Put a per-mark demotion in the `_post_gate` hook (or, for a whole-scan precondition like LibLibAI's size floor, in `_scan`), never in a `detect` override, which `detect_both` cannot see. `TestSinglePassPerception` asserts `detect_both` equals two `detect` calls field for field.
- Detection and the removal mask read one sweep: the winning box travels on `TextMarkDetection.match_box` and the registry threads the detection into the mask builder. Never let a mask path re-run its own sweep.
- `_aligned_alpha_mask` grows a dilated footprint over glyph evidence (`grow_to_glyph_evidence`). A probe that measures the ring around a footprint, such as Doubao's stroke and glow test, must align with `grow=False`, or the grown strokes move its ring past what it looks for. Replay any footprint change on real carriers and compare masks before and after: synthetic renders passed both ways in this case.
- When the research lattice runtime in `scripts/synthid_runtime/` routes by image geometry, preserve the returned `SynthIDDetection.detector` in score manifests and downstream routers. Record an inactive expert as explicitly unsupported; never attribute a routed large-image score to the fixed expert. This expert is not part of the public package.

The C2PA manifest-store JSON is not stable across reads (the reader regenerates manifest URNs and instance ids). Compare the derived `c2pa_info`, never the raw store.

`collect_metadata_record` -> `evidence_from_metadata_record` -> `identify_from_evidence` must equal `identify(path, check_visible=False, check_invisible=False)` on the same image, and can break from either side. `tests/test_metadata_record.py` pins it over the tracked fixtures; when changing either side, also re-run the local evaluation corpus.

Before changing anything in the detection path, record the detectors' exact verdicts over a local sample and diff them after. A refactor is correct only if that record is byte-identical; a change meant to fix detection must change exactly the files named in advance. When the baseline is a published release, get it with `uv run --isolated --no-project --with 'remove-ai-watermarks[heif]==<version>' python <script>`.

In `dwt_dct.py`, the bit test `peak % 36 > 18.0` lands exactly on the threshold for uint8 input, so a 1-ulp difference flips real bits: leave the transform to `pywt` however slow it looks. `tests/test_invisible_watermark.py` skips the upstream-parity test without the `detect` extra, so the verdict record is required here.

## A certified operating point is data, not a constant

`test_shipped_defaults_match_a_certified_manifest_row`, `test_shipped_dac_operating_point_matches_certified_audio_synthid_manifest`, and `test_shipped_wan21_synthid_profile_matches_certified_oracle_manifest` derive the shipped 2D video SynthID, 44.1 kHz DAC audio SynthID, and CUDA 3D Wan 2.1 video SynthID operating points from `data/evaluations/video-synthid-oracle.csv`, `data/evaluations/audio-synthid-oracle.csv`, and `data/evaluations/video-wan-oracle.csv`; never restate their literals, and record only publication-cleared repository carriers in tracked `data/evaluations/*.csv`. Anything that produces 2D VAE oracle evidence loads through `load_video_vae_runtime`, which gates the latent scaling factor and carries it on `VideoVaeRuntime` into encode and decode.

Prove a video-path refactor by building a clip from a tracked fixture with ffmpeg and requiring an identical output sha256 before and after. Keep the generated media outside the repository, and run both arms in one synced environment: a full-extras `uv sync` alone changes re-encoded H.264 packet bytes. When changing audio or video watermark removal, quality gates, or final-container muxing, run `uv run python scripts/media_removal_benchmark.py --builtin-suite --strict` (and `--provider-matrix --strict` when touching provider routing or multimodal video/audio interaction) with `--work-dir` and `--output` outside the repository.

Frame sampling compares `timestamp + 1e-9 >= next_sample_time`, so a `>=`-to-`>` mutant survives; mutate the phase or the period instead, which `test_pairing_follows_the_engine_sampling_rule_not_just_the_frame_count` catches.

## Audit regression contracts

Image output paths must describe the artifact published by the current call, including skipped invisible stages and in-place writes. Carry explicit EXIF decode state through image staging; equal dimensions do not prove that a mirror or 180-degree rotation was applied. Metadata collection must propagate late-read failures into an incomplete record, and stream-copy metadata removal must map every input stream before atomically publishing the output. Under `scheme="auto"`, audio inspection drops only explicitly inapplicable minimum-window checks (`inapplicable=True`), never decoder execution failures; `audio.verification_outcome` requires negative output coverage on every source-positive `(scheme, channel, decoder_sample_rate)`; `allow_unverified` stays distinct from `allow_positive` and `allow_quality_override` (which gates 1-second active-window `worst_window_rms_ratio` as well as global SNR/RMS); `remove_video_audio_all_streams` keeps all intermediate muxes and final packet, decoder, quality, and post-read source-hash checks inside one outer `staged_sibling` transaction; and `remove_video_all` / `remove_audio_all` copy clean inputs byte-for-byte while verifying final AI metadata inside an atomic staging path before replacing `output_path`; `AudioProvenanceReport` leaves `is_ai_generated=None` and `platform=None` on neutral non-AI C2PA transport manifests (`!markers_claim_ai`); and `_internal/audio_chunks.run_chunked_model_stem` (shared by `audio_dac.py` and `audio_snac.py`) keeps `<= 30 s` stems single-pass bit-identical while chunking `> 30 s` stems into hop-aligned ~20 s conv1d windows with two-sided context and `sin^2`/`cos^2` crossfade. User-sliced `remove_video_region` passes `allow_unmasked_donors=False` to `encode_clean_video` so frames outside `frame_range` are never copied back as clean jump-away donors; multi-region `iter_clean_video_frames` splits disjoint mask components (`_split_disjoint_masks`) before donor optical flow and inpainting so opposite-corner marks stay local to each corner; and `video_wan.can_run_wan_on_source(..., for_auto=True)` rejects `device="cuda"` when VRAM is below `8 GiB` (`WAN21_MIN_CUDA_VRAM_BYTES`) and `device="mps"` when host RAM is below `16 GiB` (`WAN21_MIN_MPS_RAM_BYTES`) so `--profile auto` only engages `Wan 2.1` on capable hardware.

Research observations must describe the decoded, hash-bound saved artifact. Keep period selection independent of confirmation patches and require explicit negative evidence. Use the metric's actual denominator in its name; normalized edit distance is not reference-normalized character error rate.

Tests that reload a module after changing environment variables must restore the environment before reloading the original state, or a temporary cache path survives teardown and later model tests silently attempt downloads. Dotenv configuration tests clear every fixture variable and seed conflicting inherited values to prove isolation.

Cross-platform tests use host-absolute synthetic interpreter paths and explicit unchanged decodes when comparing stored pixels. Execute Ubuntu Bash workflow harnesses only on POSIX hosts with Bash; keep their pure Python checks active on every platform. Round floating-point image output before uint8 conversion when quantization must preserve constant values across OpenCV builds.

OpenCV 5 draws Hershey `putText` glyphs differently from 4.x, so a calibrated template drawn with `putText` ships as a committed PNG whose recipe refuses any OpenCV but 4.x (`scripts/render_video_hershey_templates.py`, `scripts/build_openart_alpha.py`); never render one at import time.

FFmpeg 9.1 (`Lavc63.24+`) writes `encoder_delay = 47` (`576 - 529`) instead of `576` in MPEG-2 Layer III (`<= 24 kHz`) MP3 LAME `Info` headers, its `sws_graph` uses 4-tap bicubic chroma upsampling on same-size `yuv420p10le -> bgr48le` decodes, and `movenc` omits `media_time` AAC priming skip in 2-entry `elst` atoms when muxing AAC with positive `-copyts -itsoffset`; keep `_repair_mpeg2_lame_delay` in `_internal/audio_io.py`, `-sws_flags neighbor` in `video_decode._FFmpeg16BitCapture`, and `_repair_isobmff_aac_priming_elst` in `video_audio.py` so sample counts, audio start offsets, and 10-bit chroma PSNR stay exact.
