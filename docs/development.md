# Development

Standalone evaluation, calibration, and release utilities are catalogued in
[`scripts/README.md`](../scripts/README.md). They are maintainer tools rather than
installed commands, and their local data inputs remain outside the repository.

Read this reference for environment setup, dependency recovery, CI behavior, and fixture policy. The always-loaded invariants remain in [`.claude/rules/development.md`](../.claude/rules/development.md).

## Local environment

- Use `uv sync --frozen --extra dev` and add only the feature extras needed for the task.
- Do not use `uv pip install` for development tools. It can re-resolve `uv.lock` outside the compatible ML dependency set.
- A default-only sync removes every pixel and model package by design. Package imports remain light through lazy exports.
- On an unreliable connection, sync `dev` plus only the required feature extras, such as `diffusion`, and run the checks directly instead of downloading every optional learned backend.
- Run `uv` from the repository root or it may create a bare environment without the project dependencies.

`maintain.sh` defaults to a deterministic commit gate (`uv sync --frozen --all-extras`, `pyright src/`, `pytest -n auto`, plus a fix-aware lockfile audit when `uv.lock` or `pyproject.toml` changed). Use `./maintain.sh --release` (or `GATE_RELEASE=1`) before a release or tag to run `uv sync --all-extras` and the unconditional fix-aware lockfile audit, and `./maintain.sh --deps` to check `uv-outdated` alongside the security audit. Syncing back down from `--all-extras` to `--extra dev` can leave `opencv-python-headless` half-removed: `import cv2` then succeeds against an empty namespace while `cv2.INTER_LINEAR` is gone, which surfaces as a suite that stalls or reports hundreds of unrelated failures. Repair it with `uv sync --frozen --extra dev --reinstall-package opencv-python-headless` rather than re-reading the diff. `opencv-python-headless`, `opencv-python` (from the dev group's `invisible-watermark`) and `opencv-contrib-python` (from PaddleX under `text-draft`, pinned at 4.10.0.84) all install into one `cv2` directory, so the `text-draft` extra and a `[tool.uv]` constraint hold all three at that version. Mixed versions made a fresh `uv sync --all-extras` fail with `partially initialized module 'cv2' has no attribute 'gapi_wip_gst_GStreamerPipeline'` until 2026-10-23; if it reappears after a PaddleX upgrade, move the pin to PaddleX's new version rather than reinstalling packages.

Pyright is only meaningful with the extras its imports need. Scoped to `src/`, a lean environment reports `TrustMark`, `transformers` and `huggingface_hub` as unresolved, which reads as a type error and is not one; add `--extra trustmark --extra diffusion --extra source-classify` before believing it.

The optional TrustMark decoder downloads weights into its installed package directory. After pruning that extra, a leftover weights directory can make availability checks see an empty namespace package. If Pyright reports an unknown `TrustMark` import and `find_spec("trustmark")` returns a loader-less spec, remove that regenerable remnant from the active virtual environment and resync.

### Known security-gate blocks

`maintain.sh` and the CI `security` job run a fix-aware `uv audit --locked --output-format json` check (or `~/.claude/bin/audit-lockfile.py` when present): every vulnerability is printed without suppression, and the check blocks only when a fixed version is published, an adverse status exists, or the scanner itself fails. `tests/test_maintenance.py` exercises fixable, unfixed, and nonzero-scanner-exit cases with isolated command stubs. Do not add advisory ignores or suppress scanner output. Run and report Ruff, Pyright scoped to `src/`, and tests separately when a fixable security finding blocks the gate.

Rechecked on 2026-12-29 against the locked versions and the advisory sources:

- `pillow 13.0.0`, a core dependency, is reported under
  [GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9) /
  [CVE-2026-137940](https://nvd.nist.gov/vuln/detail/CVE-2026-137940)
  (`ImageMath` integer division/modulo hardware exception). No patched release
  is published yet, so the fix-aware audit prints the finding without blocking
  the gate (`src/` does not call `PIL.ImageMath`).
- `lightning` and `pytorch-lightning`, pulled by the optional `trustmark`
  extra, remain at or above 2.6.6, which cleared PYSEC-2026-3624 and
  PYSEC-2026-3967; do not reintroduce an older transitive resolution.
- `accelerate`, required by the diffusion stack, was affected by
  [GHSA-4j2p-28q2-5m79](https://github.com/advisories/GHSA-4j2p-28q2-5m79)
  and PYSEC-2026-3804 (`<= 1.14.0`). The lock carries a newer release outside
  that advisory range, though upstream closed the sanitizer PRs
  ([#4138](https://github.com/huggingface/accelerate/pull/4138),
  [#4214](https://github.com/huggingface/accelerate/pull/4214)) without
  merging; the project has no direct call to `load_checkpoint_in_model` or
  `load_checkpoint_and_dispatch`.

When a new block appears, or before carrying one forward, rerun `uv audit --locked` and check
PyPI for a fixed release. Upgrade a fixed package with
`uv lock --upgrade-package <package>` and rerun the gate. Removing the current
dependency would remove a supported optional feature, so that is not a
maintenance-only repair.

Minor-only lock refreshes must retain each package's current major and lower
bound. Use version-qualified `uv lock --upgrade-package` arguments, inspect a
`--dry-run` first, and compare the resulting package versions. NumPy has two
Python-dependent branches, so apply separate constraints on either side of
Python 3.13. A blanket upgrade can both cross a NumPy major and downgrade a
neighboring OCR package to satisfy the new graph.

### Dependency compatibility bounds

The published extras and Dependabot configuration carry matching bounds:

- Transformers stays below 6 while tokenizers stays on the verified `<0.24`
  line (`0.23.x` stable resolves cleanly with Transformers `5.16+`, whereas an
  earlier `0.23.0rc0` release candidate broke CLIP tokenizer initialization).
  Revalidate tokenizer construction and the model-loading paths before lifting
  major/minor bounds.
- Hugging Face Hub stays below 3 in every extra that names it, matching
  Diffusers `0.43+` (`huggingface-hub>=1.32.0,<3.0`) so Hub-only extras remain
  composable with `diffusion`. Recheck Diffusers' declared requirements before
  lifting the Hub bound.
- C2PA requires 0.38.0 or newer and uses an explicit per-reader certificate
  profile. Its Rust SDK 0.91.0 clears the bundled EKUs when loading empty trust
  settings, which otherwise rejects the OpenAI and Microsoft signing
  certificates in five committed fixtures. The profile restores those EKUs
  without installing trust anchors or bypassing certificate validation.
  Cause, upstream sources, and regression guards are in
  [Module internals, C2PA](module-internals.md#c2pa). Recheck both positive
  certificate acceptance and negative credential, signature, and asset-binding
  validation when upgrading the reader; retain every SDK validation status.
  The reader stays below 0.39: c2pa-python 0.39.0 (c2pa-rs 0.92) reports the
  committed fixtures' valid signatures as `unknown` and accepts a rejected
  signer certificate, which fails the C2PA validation suite on every CI target.
  Lift the bound only for a release that passes that suite unchanged.

The OpenCV headless pin follows PaddleX's contrib build, and Dependabot excludes
newer headless builds until that shared runtime can move together. The lock
regression checks that every OpenCV distribution uses the same build.

C2PA lock constraints exclude incomplete binary releases only on affected operating
systems. The regression reads the shipping CI matrix, selects each target's locked
reader by its resolution markers, and verifies that a compatible wheel is present.
It does not install or execute packages from another platform. Dependabot skips
these incomplete C2PA versions because its grouped updates force a single version
across all platforms; the platform-aware lock can retain a version where its
wheels are available.

Dependabot ignore entries mirror these compatibility bounds. Its failed
2026-09-30 run named the active Python 3.11 interpreter in a generic resolver
hint, but the actual conflicts were the tokenizer and Hub requirements above;
reducing the supported Python range does not fix them.

## CI

The release gate checks the live C2PA registry. The separate
`c2pa-registry.yml` workflow also checks it on demand and after changes to the
sync script, snapshot or workflow on main. Transient connection errors and
HTTP 502, 503 and 504 get two retries. A stale snapshot still fails the check.

`.github/workflows/test.yml` runs Ruff lint and format checks (Pyright scoped to
`src/` runs in the local `--all-extras` `maintain.sh` gate rather than in the
lean `--extra dev` CI `lint` job), an Ubuntu test matrix at the floor and latest
supported Python minors (`3.11` and `3.14`) with default plus development
dependencies and pytest-xdist, cross-platform `3.14` coverage (Windows on every
`main` push; macOS nightly, on `v*` release tags, and on manual dispatch), and a
separate Ubuntu `video-e2e` job (`3.12`) that activates
the packaged offline FFmpeg/ffprobe pair on PATH to
run the full-clip video test, the video fidelity probe, experimental Seedance
profile and study integration tests, video audio and message tests, and the
media removal benchmark tests. FFmpeg-dependent cases skip when those binaries are
absent from the general matrix; pure study and profile tests remain active.
Diffusion and model-running tests skip in that matrix; metadata, identification,
visible removal, the DWT-DCT decoder, and the OpenCV eraser remain covered across
operating systems. Each matrix job requires the offline video payload;
`test_video_tools.py` then exercises real encoding, probing, audio muxing,
Seedance delivery, and metadata stripping with an empty `PATH`.

A `transport-contract-python-314` job installs only the runtime `pixels` and
`heif` extras into a clean Python 3.14 environment and runs the versioned
forensic-metadata, metadata-record, and pixel-evidence transport contract tests.

A separate `security` job runs the same fix-aware `uv audit` lockfile scan as
`maintain.sh`: every finding is printed without suppression, and the job fails
only when a fixed release is published, an adverse status exists, or the scanner
fails; see [Known security-gate blocks](#known-security-gate-blocks).
Vulnerability reporting is described in [`SECURITY.md`](../SECURITY.md).

Keep `uv.lock` compatible with `uv sync --frozen`. Dependency pull-request checks use GitHub's merge result against current `main`; if `main` moves, merge it locally and rerun the full gate because a newer linter can expose stale directives in later code.

`test.yml` runs one concurrency group per ref with `cancel-in-progress: ${{ github.event_name == 'pull_request' }}`, so newer commits on a pull request cancel the previous run mid-flight while pushes to `main` run to completion. A cancelled PR run is not a failure verdict: the superseding run's head includes the cancelled commits as ancestors, so watch that run to completion instead of retrying the push.

Release and distribution behavior is canonical in [`release-and-distribution.md`](release-and-distribution.md).

## Fixture and data policy

[`../data/README.md`](../data/README.md) is the source of truth:

- executable provenance fixtures live under `data/fixtures/`;
- minimal controlled detector inputs live under `data/calibration/`;
- canonical provider-oracle originals and their manifests live under `data/synthid/`;
- evaluation-only ground truth lives under `data/evaluations/`;
- runtime detector assets live in the package; unregistered research candidates remain outside the shipped wheel.

Store each binary once. Point tests and manifests at its canonical path. Keep generated and cleaned outputs outside the repository and retain only reproducible public records allowed by the data policy.

Use synthetic byte blobs for unsupported format paths and deterministic generated negatives where a real negative fixture is unnecessary. Detection and removal tests must preserve their format-specific invariants.
