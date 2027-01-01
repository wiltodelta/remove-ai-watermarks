# Maintainer scripts

These scripts are development and evaluation tools, not installed CLI commands. Run
them from the repository root with `uv run python scripts/<name>.py --help`. Inputs
under `.local-eval/` and generated reports remain untracked unless a data README
explicitly names a tracked canonical result.

## Audits and release checks

| Script | Purpose |
| --- | --- |
| `benchmark_text_apple.py` | Add an on-device Apple Intelligence baseline on macOS. |
| `benchmark_text_exact.py` | Verify exact Unicode and serialized-carrier recovery through the API and CLI. |
| `benchmark_text_exact_peers.py` | Compare exact recovery and clean preservation against pinned open-source sanitizers. |
| `benchmark_text_kgw_receipts.py` | Score sealed paired trials with a pinned local KGW reference. |
| `benchmark_text_kgw_sources.py` | Generate and qualify matched local KGW-marked and clean source pairs. |
| `benchmark_text_local_repair.py` | Generate paired text repair trials through a local endpoint. |
| `benchmark_text_pairs.py` | Bind one or two blind fidelity reviews and score paired marked and clean trials. |
| `benchmark_text_reflip.py` | Add a pinned local ReFlip paraphrase or infill baseline. |
| `benchmark_text_threefry_receipts.py` | Score sealed paired trials and verify Threefry reference and library parity. |
| `benchmark_text_threefry_sources.py` | Generate and qualify matched local Threefry-marked and clean source pairs. |
| `corpus_gap_scan.py` | Inventory `identify`, metadata markers, normalized C2PA review fields, unattributed outcomes, errors, and gap candidates over a full or date-bounded corpus. Its schema-versioned checkpoint resumes safely after interruption. |
| `detection_timing.py` | Record per-method metadata and verdict timings. |
| `detection_timing_report.py` | Aggregate timing records by method and segment. |
| `fidelity_metrics.py` | Compute objective image-fidelity metrics for paired outputs. |
| `invisible_quality_audit.py` | Pair originals and invisible-removal outputs for quality review. |
| `metadata_removal_audit.py` | Check metadata detection/removal parity over a corpus. |
| `pill_gate_audit.py` | Measure the Jimeng pill detector on the product path. |
| `media_removal_benchmark.py` | Run the public audio and video removal pipelines over clean controls and marked inputs (`--builtin-suite`, `--manifest`), run the 3-mode real-provider verification matrix (`--provider-matrix`), and score external outputs on the same gates (`--external-outputs-dir`). |
| `provider_oracle_audio_apis.py` | Implement the direct ElevenLabs, Cartesia, and Resemble watermark-detection API adapters for the unified provider-oracle runner. |
| `provider_oracle_web.py` | Implement isolated Playwright submissions for the unified provider-oracle runner. |
| `provider_oracle_microsoft.py` | Call Microsoft's Content Provenance API with hash-bound public media and Azure CLI authentication. |
| `provider_oracles.py` | Plan API-first and drive hash-bound Google, OpenAI, Microsoft, Meta, ElevenLabs, Cartesia, Resemble, and Kling oracle checks. |
| `real_examples_e2e.py` | Run end-to-end confidence checks over local examples. |
| `record_parity_audit.py` | Compare record-based and file-based identification. |
| `resource_ceilings.py` | Measure peak RSS and runtime for fill backends. |
| `robustness_suite.py` | Exercise CLI failures on adversarial and degenerate inputs. |
| `sidecar_regression.py` | Compare current identification with recorded sidecars. |
| `smoke_matrix.py` | Exercise CLI parameter choices on real local data. |
| `video_fidelity_probe.py` | Compare delivered video fidelity with its source. |
| `visible_eval.py` | Benchmark the adjudicated registry subset and expose unmeasured marks as scope-zero rows. |
| `visible_removal_audit.py` | Audit visible-removal results over a local corpus. |
| `watermark_benchmark.py` | Run hash-pinned image cases while keeping detection, removal observation, and fidelity separate. |
| `watermark_benchmark_report.py` | Aggregate repeated benchmark results with artifact-aware counts and separate cold/warm timing. |
| `watermark_benchmark_resources.py` | Measure fresh-process wall time and absolute peak RSS for benchmark manifests. |
| `audioseal_experiment.py` | Run the development-only local AudioSeal audio-provenance experiment. |
| `audioseal_oracle.py` | Development facade for the shared pinned AudioSeal model implementation. |
| `benchmark_alimark_reference.py` | Replay frozen synthetic text with the external author's AliMark detector. |
| `benchmark_automark_reference.py` | Replay selected AutoMark author detectors on frozen synthetic text. |
| `benchmark_automark_submission.py` | Replay one content-addressed AutoMark submission on frozen local text. |
| `benchmark_c2pa_text.py` | Replay published C2PA text vectors and check exact restoration with an independent decoder. |
| `benchmark_dipper_reference.py` | Replay frozen text with the DIPPER paper's published NumPy KGW detector. |
| `benchmark_postmark_reference.py` | Replay synthetic inputs with the external author's PostMark word selector and detector. |
| `benchmark_text_fidelity.py` | Evaluate local NLI support on synthetic fidelity pairs without truncation. |
| `benchmark_text_rank.py` | Freeze detector-blind selections from a prepared bank of sentence alternatives. |
| `benchmark_text_schemes.py` | Benchmark library rewrites against an external, revision-recorded MarkLLM checkout. |
| `benchmark_text_source_sampling.py` | Shared offline checkpoint sampling for the source benchmark commands. |
| `benchmark_textseal_reference.py` | Evaluate local rewrites against the author's TextSeal reference implementations. |
| `capcut_receipts.py` | Offline checks of captured CapCut supported-signal receipts (not a decoder). |
| `openai_provenance_check.py` | Retired uploader; use `scripts/provider_oracles.py check-openai` instead. |
| `perth_oracle.py` | Development facade for the shared hash-pinned public Perth v1 model. |
| `perth_pixelseal_study.py` | Build and run the local Perth and PixelSeal benchmark study. |
| `pixelseal_oracle.py` | Revision-pinned local PixelSeal oracle for development-only benchmarks. |
| `seedance_video_study.py` | Run local, hash-bound Seedance experiments without uploads or removal certification. |
| `skill_eval.py` | Run agent-skill behavioral evals to check skill selection and adherence. |
| `skill_eval_stub.py` | Recording CLI stand-in used by `skill_eval.py`. |
| `validate_text_watermarks.py` | Validate local prose regeneration with research-owned SynthID-Text keys. |
| `videoseal_oracle.py` | Revision-pinned local VideoSeal oracle for development-only benchmarks. |
| `videoseal_temporal_study.py` | Run the development-only VideoSeal temporal evaluation study. |
| `watermark_forgery_study.py` | Run the development-only four-state and double-embedding watermark forgery study. |
| `wavmark_oracle.py` | Development import interface for the shared pinned public WavMark model. |

## Calibration and corpus preparation

| Script | Purpose |
| --- | --- |
| `contentseal_transforms.py` | Reproduce and hash-check deterministic Content Seal variants. |
| `detector_response.py` | Measure detector response over mark size, contrast, background, and aspect. |
| `fill_quality.py` | Measure visible-fill quality against constructed ground truth. |
| `ladder_headroom.py` | Measure recall cost from the coarse scale ladder. |
| `registered_mark_calibrate.py` | Measure a registered detector without conflating visual positives, metadata cohorts, adjudicated negatives, and unlabeled controls. |
| `synthid_corpus.py` | Ingest and inspect the local SynthID reference corpus. |
| `vendor_cohort_harvest.py` | Partition TC260 carriers by producer code. |
| `vendor_mark_calibrate.py` | Calibrate a candidate vendor text detector. |
| `visible_alpha_solve.py` | Rebuild visible-watermark alpha assets from controlled captures and the cleared Qwen symbol fixture. |
| `visible_groundtruth.py` | Consolidate blinded contact-sheet labels into ground truth. |
| `visible_positives.py` | Resumably scan registered marks plus metadata cohorts, and build blinded native-detail bands for uncovered and unbiased quiet samples. |
| `visible_recall_sample.py` | Build an unbiased blinded sample for recall measurement. |
| `visible_sheets.py` | Build blinded contact sheets for relaxation candidates. |
| `watermark_benchmark_cohort.py` | Build the deterministic synthetic DWT-DCT and TrustMark cohort consumed by `watermark_benchmark.py`. |
| `watermark_benchmark_real_cohort.py` | Build a publication-cleared, provider-paired and content-stratified real-image cohort. |
| `publish_source_classify_hf.py` | Upload the derivative 10-provider source-pipeline model (`multi-provider-source-v12.npz`), `config.json`, and public card bundle (`README.md`, `benchmark-card.png`, `metrics.json`, `website-content.json`, `infer.py`, `benchmark.py`, `demo.ipynb`, plus the `transformers` `trust_remote_code` wrapper modules) to Hugging Face (`wiltodelta/raiw-source-classify` and search alias `wiltodelta/ai-image-detector`) and/or sync the standalone GitHub repository (including the installable `raiw_source_classify` package, GitHub Action `action.yml`, FiftyOne plugin `fiftyone_plugin/`, `Dockerfile`, Replicate `cog.yaml` + `predict.py`, and GHCR/PyPI workflows) and release `wiltodelta/raiw-source-classify` (`--target {hf,github,both}`, `--stage-github-only`). Triggered automatically on `main` pushes by `publish-source-classify-hf.yml`. |
| `render_source_classify_benchmark_card.py` | Render `docs/source-classify-hf/benchmark-card.png` from `docs/source-classify-hf/metrics.json` and `docs/ai-image-detector-leaderboard/data/leaderboard.json`, stamping `tEXt` freshness metadata (`--check` verifies parity). |
| `sync_ai_detector_leaderboard.py` | Verify parity with `docs/source-classify-hf/metrics.json`, optionally recompute the 578-image open benchmark row on CPU, synchronize `docs/ai-image-detector-leaderboard/` to Hugging Face Space `wiltodelta/ai-image-detector-leaderboard`, export `AI Detector Arena` and `DFBench Image 2025` submission artifacts, evaluate pinned external suites (`NTIRE 2026`, `OpenFake`, `OmniFake-SET/OOD`, `CommunityForensics-Eval`), and audit external benchmark surfaces for drift. |
| `verify_engine_selection_fixtures.py` | Verify hashes, dimensions, and prompt pairing in the tracked auto-engine content matrix. |
| `calibrate_generic_ai_label.py` | Run the synthetic recall/precision sweep for `generic_ai_label_engine`'s detection gate. |
| `watermark_benchmark_audio_cohort.py` | Build a local synthetic audio-watermark benchmark cohort. |
| `watermark_benchmark_video_cohort.py` | Build a local synthetic video-watermark benchmark cohort. |

## Research and diagnostic prototypes

| Script | Purpose |
| --- | --- |
| `cjk_tail_probe.py` | Test a generic template for otherwise uncovered CJK labels. |
| `controlnet_sweep.py` | Sweep the historical ControlNet removal prototype. |
| `analyze_engine_selection_study.py` | Reduce engine-study output to paired deltas and exact sign tests. |
| `infer_text_lines.py` | Draft stable source-text lines without modifying pixels. |
| `qwen_scrub_prototype.py` | Probe low-strength Qwen regeneration on a GPU. |
| `restore_source_band.py` | Reproduce the qualified model-independent two-seed Chroma frequency-band selector for 1024 x 1024 brothy-bowl photographs. |
| `restore_source_detail.py` | Reproduce the qualified Qwen high-frequency source-detail compositor for simple product photographs. |
| `selective_text_restoration.py` | Evaluate text restoration over a scrubbed image. |
| `synthid_pixel_probe.py` | Run the experimental local SynthID carrier probe. |
| `rewatermarking_study.py` | Measure same-encoder message replacement and decoded-pixel fidelity on publication-cleared images with the open DWT-DCT, TrustMark, and VideoSeal image encoders. |
| `rewatermarking_video_study.py` | Measure VideoSeal message replacement and mean PSNR on saved synthetic and publication-cleared MP4 clips. |
| `rewatermarking_synthid_candidates.py` | Remove visible AI marks and metadata, then prepare native-resolution controls and VideoSeal-overlaid variants from two cleared SynthID-positive originals without making provider requests. |
| `video_synthid_sweep.py` | Build oracle-gated video regeneration candidates. |
| `video_structure_probe.py` | Measure native-pixel structure and source-relative video motion. |
| `video_synthid_blend.py` | Reproduce the tested 70/30 blend of two independently regenerated Veo videos. |
| `train_prod_h100.py` | Isolated CUDA H100/A100 bf16 SFT + offline iterative DPO training pipeline for text rewriters. |
| `train_style_rewriter.py` | Experimental SFT + DPO/GRPO factual style-rewriter harness for AI-detector research. |
| `synthid_adaptive_carrier_suppress.py` | Suppress a recovered periodic carrier without image regeneration. |
| `synthid_affine_lattice_probe.py` | Probe a periodic carrier lattice and codeword with split confirmation. |
| `synthid_color_space_probe.py` | Compare an exact-geometry phase carrier across color spaces. |
| `synthid_conformal_cascade.py` | Calibrate a versioned SynthID expert bank without forcing binary verdicts. |
| `synthid_confound_probe.py` | Measure how well non-watermark confounds predict provider SynthID labels. |
| `synthid_consensus_probe.py` | Discover a polarity-invariant spectral carrier from low-texture groups. |
| `synthid_cyclostationary_probe.py` | Probe complex cross-spectral coupling at preregistered carrier shifts. |
| `synthid_ensemble_attack.py` | Build pixel-only alternating-projection candidates for the ensemble detector. |
| `synthid_ensemble_detector.py` | Run a positive-only exact-geometry SynthID research detector. |
| `synthid_fragment_attack.py` | Build non-generative spatial-fragmentation SynthID attack candidates. |
| `synthid_hybrid_attack.py` | Build non-generative hybrid phase-projection and fragmentation candidates. |
| `synthid_oracle_batch.py` | Build and verify an immutable confirmatory batch for a SynthID oracle. |
| `synthid_periodic_tile.py` | Compatibility imports for shared periodic-residual helpers. |
| `synthid_periodic_tile_ablation.py` | Measure whether a frozen periodic tile causally controls local carrier scores. |
| `synthid_periodic_tile_probe.py` | Discover and evaluate an exact-geometry periodic residual carrier. |
| `synthid_phase_carrier.py` | Discover and evaluate an exact-geometry phase-carrier hypothesis. |
| `synthid_phase_registration.py` | Shared bounded translation registration for phase-carrier probes. |
| `synthid_pixel_attack.py` | Build deterministic, pixel-only SynthID attack candidates and controls. |
| `synthid_research_inventory.py` | Inventory local SynthID research images without assigning evidence labels. |
| `synthid_research_manifest.py` | Audit a private SynthID research manifest before training or evaluation. |
| `synthid_routed_detector.py` | Score images and apply the conservative SynthID expert-bank router. |
| `synthid_routed_expert_bank.py` | Route SynthID pixel experts without an unsafe union of overlapping positives. |
| `synthid_runtime_expert_scores.py` | Export named fixed, large, and routed registered observations. |
| `synthid_spectral_probe.py` | Analyze wavelet and spectral structure from exact image pairs. |
| `synthid_tile_attack.py` | Estimate and subtract a periodic SynthID residual tile without regeneration. |
| `synthid_v3_carrier_subtract.py` | Build pixel-only V3 carrier-subtraction candidates and matched controls. |
| `synthid_v3_codebook_probe.py` | Independently evaluate a numeric reverse-SynthID V3 NPZ codebook. |

## Generated assets

| Script | Purpose |
| --- | --- |
| `build_openart_alpha.py` | Build the provisional synthetic OpenArt alpha asset (requires OpenCV 4.x). |
| `generate_text_emoji_flag_codes.py` | Generate valid emoji flag tag codes from pinned CLDR 48.2 validity data. |
| `generate_text_unicode_variants.py` | Generate registered variation pairs from pinned Unicode data. |
| `render_overlay_variants.py` | Rebuild synthetic silhouettes for additional AI disclosure layouts. |
| `render_pill_silhouette.py` | Render the synthetic Jimeng pill silhouette. |
| `render_text_rewriter_card.py` | Render and verify `docs/text-rewriter-hf/humanizer-card.png` against `metrics.json`. |
| `render_vendor_silhouettes.py` | Render synthetic vendor text-mark silhouettes. |
| `render_video_hershey_templates.py` | Render frozen OpenCV 4.x Hershey-font video templates for Dola and Kling. |
| `render_visible_examples.py` | Render the visible-mark example gallery under `data/fixtures/visible/`. |
| `sync_c2pa_soft_bindings.py` | Validate the official C2PA soft-binding registry and refresh its pinned runtime snapshot. |

`./maintain.sh --release` and the dedicated C2PA workflow run
`sync_c2pa_soft_bindings.py --check`. A stale snapshot fails the check and
prints the refresh command. Run it without `--check` to update the snapshot.

## Shared helpers

`_card_render.py` provides shared local font inlining and headless-Chrome HTML-to-PNG card rendering for release cards; `_corpus_scan.py` provides deterministic corpus walks and append-safe JSONL
checkpoints; `_isolated_image_workers.py` isolates native image work in fresh
interpreters without parent-process fallback; `_plain_console.py` provides
plain-text fallbacks for Rich output; and `_text_eval.py` contains
normalization helpers shared by text-evaluation scripts.
`engine_selection_manifest.py` owns the content-matrix schema and validation
shared by its integrity check and the real-image benchmark builder.
