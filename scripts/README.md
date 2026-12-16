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

## Generated assets

| Script | Purpose |
| --- | --- |
| `render_pill_silhouette.py` | Render the synthetic Jimeng pill silhouette. |
| `render_vendor_silhouettes.py` | Render synthetic vendor text-mark silhouettes. |
| `sync_c2pa_soft_bindings.py` | Validate the official C2PA soft-binding registry and refresh its pinned runtime snapshot. |

`maintain.sh` and the CI lint job run `sync_c2pa_soft_bindings.py --check`, so an
upstream registry change fails with the refresh command instead of silently
leaving new algorithms unnamed. The check and runtime parser are read-only;
running the sync command without `--check` is the explicit snapshot update.

## Shared helpers

`_plain_console.py` provides plain-text fallbacks for Rich output, and
`_text_eval.py` contains normalization helpers shared by text-evaluation scripts.
`engine_selection_manifest.py` owns the content-matrix schema and validation
shared by its integrity check and the real-image benchmark builder.
