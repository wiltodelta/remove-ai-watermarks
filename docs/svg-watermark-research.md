# SVG and Vector AI Watermark and Provenance Research

> Research survey, live provider capture audit, and gap analysis against
> `remove-ai-watermarks` v0.94.7 (snapshot date: 2026-12-28). Every claim
> distinguishes **verified evidence** (primary specifications, live captures
> indexed in [`data/captures/2026-12-svg/manifest.csv`](../data/captures/2026-12-svg/manifest.csv),
> vendor documentation, source code, or local tests) from **hypotheses still
> requiring live SVG sample captures**. Vendor behavior may change
> independently of this package.

This document surveys AI provenance and watermarking mechanisms for Scalable
Vector Graphics (`image/svg+xml`), audits relevant standards and open-source
tooling, evaluates the exact coverage and gaps of `remove-ai-watermarks`
v0.94.7, and proposes a prioritized implementation roadmap plus the live sample
captures needed before writing code.

---

## 1. Taxonomy of SVG provenance and watermark layers

Unlike flat raster images (pixel grids) or plain text (token streams), an SVG
file is a **hybrid XML document** that can simultaneously hold XML metadata,
cryptographic manifests, embedded raster images, visible vector geometry,
editable `<text>` nodes, and executable CSS/DOM attributes. Provenance and
watermarking therefore span four distinct technical layers:

```mermaid
flowchart TD
    Input["Input SVG (`image/svg+xml`)"] --> L1["Layer 1: XML / Container Metadata & Text Provenance"]
    Input --> L2["Layer 2: Embedded Raster Payloads (`data:image/...`)"]
    Input --> L3["Layer 3: Visible Vector Watermarks"]
    Input --> L4["Layer 4: Invisible Geometric & Structural Marks"]

    L1 --> L1A["C2PA 2.x Appendix A.3.3<br/>`<metadata><c2pa:manifest>` (Base64 JUMBF)<br/>+ XMP `<?xpacket?>` remote manifest URL"]
    L1 --> L1B["XMP / RDF / IPTC / TC260 in `<metadata>`<br/>`DigitalSourceType`, `AISystemUsed`, `CreatorTool`, `TC260:AIGC`"]
    L1 --> L1C["Non-XMP XML & Text Wrappers<br/>C2PA A.9 comments, generator comments, `data-*`,<br/>`C2PATXT`, `VSRMark`, Unicode stego"]

    L2 --> L2A["Raster Container Metadata<br/>`<image>`, `<feImage>`, CSS `url(...)`, `<foreignObject>`<br/>C2PA JUMBF, EXIF, XMP, PNG chunks, AVIF/HEIF"]
    L2 --> L2B["Raster Pixel Watermarks<br/>Invisible SynthID / TrustMark / InvisMark / DWT-DCT<br/>Visible corner logos (e.g. Gemini sparkle)"]

    L3 --> L3A["Discrete DOM Overlays<br/>Corner `<g>`, `<text>`, `<path>` AI badges<br/>(in-scope AI marks only; stock previews out of scope)"]

    L4 --> L4A["Academic / Unconfirmed in Production<br/>Coordinate/Bezier perturbation, Fourier descriptors,<br/>DeepMorph, zero-watermarking, XML attribute/order stego"]
```

| Layer | Signal family | Examples | Local detection | Removal mechanism | Fidelity & caveats |
| --- | --- | --- | --- | --- | --- |
| **1A. Native C2PA SVG** | C2PA 2.x Appendix A.3.3 Base64 JUMBF inside `<metadata><c2pa:manifest>` and XMP `<?xpacket?>` remote manifest URLs | Anthropic Claude Files, Runware Recraft (`contentMarking="c2pa"`), Adobe Illustrator <= 29.3 / Firefly, `c2patool` | **Deterministic** via `c2pa-python` (`c2pa-rs` `SvgIO`) and XML/JUMBF parsing | Remove `<c2pa:manifest>` (and unused `xmlns:c2pa` / empty `<metadata>` / XMP `dcterms:provenance`) | **Lossless** on vector graphics and standard non-AI metadata |
| **1B. XML/XMP/IPTC/TC260 metadata** | XMP/RDF packets inside `<metadata>`, generator XML comments, `data-*` attributes | Adobe Illustrator/Firefly `<x:xmpmeta>`, IPTC `trainedAlgorithmicMedia`, `Iptc4xmpExt:AISystemUsed`, `xmp:CreatorTool`, China TC260 `AIGC` | **Deterministic** via XML/XMP parsing | Surgical removal of AI declarations while preserving standard copyright/author metadata and accessibility `<title>`/`<desc>` | **Lossless**; avoid blindly deleting `<title>` or `<desc>` (screen-reader accessibility) |
| **1C. Text/character wrappers** | C2PA A.9 ASCII Armor in XML comments, `C2PATXT\0`, `VSRMark`, Unicode steganography in `<text>` or comments | Generic C2PA A.9 wrappers (non-normative for SVG), stego in `<text>` nodes | **Deterministic** (already in `text.py`) | Codepoint and comment-block stripping (`text metadata`) | **Lossless** on visible markup and text |
| **2A. Embedded raster metadata** | AI metadata inside `data:image/...;base64,...` rasters | Gemini `gemini-nano-banana-3` `SVG_LAYERING` `<image>` / `<feImage>`, CSS `url(data:image/...)`, `<foreignObject>` `<img>` | **Deterministic** via decoded container scan (`metadata.py`) | Lossless per-raster container strip + re-encode base64 | **Lossless** on embedded pixels; **does not remove pixel watermarks** |
| **2B. Embedded raster pixel marks** | Visible logos or invisible pixel watermarks inside embedded rasters | SynthID, Adobe TrustMark, Microsoft InvisMark, visible Gemini sparkle inside hybrid SVG layers | **Key-gated** (SynthID/InvisMark) or pixel detector (visible/TrustMark/DWT-DCT) | Requires decoding embedded raster and running pixel visible/invisible pipeline (not implemented for SVG) | **Lossy**; high risk to RGBA alpha edges and layer alignment in hybrid SVGs |
| **3. Visible vector marks** | Rendered corner badges, `<text>` labels, or `<g>`/`<path>` AI overlays | Hypothesized free-tier AI generator badges (none confirmed yet on native AI SVG exports) | Structural/geometric heuristics or rasterized template detection | Subtree removal if isolated `<g>`/`<text>`, or geometric clipping if merged | Strictly limited to **AI-generation labels**; stock/marketplace previews are out of scope |
| **4. Invisible geometric / structural** | Coordinate/Bezier perturbation, zero-watermarking, XML/attribute steganography | Academic only: Ohbuchi (2002), Solachidis & Pitas (2001), Voigt & Busch (2002/2005), DeepMorph (2020), FontGuard (2025) | **Key-gated or external registry** (zero-watermarking); **no confirmed production AI deployment** | Canonicalization/precision rounding breaks fragile LSB/XML stego; strong geometric marks require curve refitting | Do **not** perturb geometry without a confirmed production target |

---

## 2. Survey of production AI SVG and vector generators

The table and provider notes below strictly separate **verified primary-source
evidence** from **hypotheses that still need real SVG sample captures**.

| Generator / Platform | Vector Output Mode | Verified Provenance / Watermark Evidence | Unverified / Needs Live SVG Sample |
| --- | --- | --- | --- |
| **Anthropic Claude** (Files API, claude.ai, Claude Code, Cowork, Claude Tag) | Code-executed / downloaded `.svg` files; Artifacts "Download as SVG" | **Verified live (`claude-web/sonnet-5-6-artifact-coffee-mug.svg`, 8,972 B):** Even Free-plan `claude.ai` Artifact "Download as SVG" attaches a valid **C2PA 2.4 Appendix A.3.3** `<metadata><c2pa:manifest>` placed at the **end** of the SVG before `</svg>`, with `xmlns:c2pa="http://c2pa.org/manifest"`, `Claim_Generator_InfoName="Anthropic Files 1.0.0"`, `SpecVersion="2.4.0"`, `ActionsAction="c2pa.opened, com.anthropic.claude.provided"`, `com.anthropic.origin-confidence="unknown"`, and valid `assertion.dataHash.match`. Neutral transport signer, not an AI-source claim. | Whether long `<text>` nodes inside Claude SVGs carry Claude's statistical text watermark. |
| **Google Gemini** (`gemini-nano-banana-3` `SVG_LAYERING`, direct API & Higgsfield) | Hybrid `.svg` with live `<text>`, `<g>` groups, SVG `<filter>` shadows, and embedded base64 rasters (`imageConfig.task = "SVG_LAYERING"`) | **Verified live (`gemini-api/nano-banana-3-svg-layering.svg`, 11.58 MB; `higgsfield/nano-banana-3.svg`, 2.30 MB):** Zero top-level `<metadata>` or C2PA A.3.3. Embeds 2 base64 rasters (`<image href="data:image/png;base64,...">` transparent RGBA foreground cutout + `<image href="data:image/jpeg;base64,...">` RGB background), BOTH carrying valid signed Google LLC C2PA (`Google C2PA Core Generator Library`, `trainedAlgorithmicMedia`, `SynthID watermark present`). **SynthID oracle (`gemini-web`) after stripping all C2PA metadata:** foreground RGBA PNG returned **`detected`**; low-detail beige backdrop JPEG returned **`indeterminate`**. Higgsfield re-serializes XML with `<ns0:svg xmlns:ns0="http://www.w3.org/2000/svg">` and inlines `@font-face` `data:font/ttf;base64,...` while keeping both signed rasters intact; `<ns0:svg>` causes `c2pa-rs 0.91` (`c2pa-python 0.38`) to error (`root element must be "svg", found "ns0:svg"`). | Whether consumer Gemini web app `SVG_LAYERING` (when available) adds a visible sparkle onto embedded rasters. |
| **Adobe Firefly (Text to Vector) & Illustrator (Text to Vector Graphic)** | Native editable vector `.svg` | **Verified (Adobe Help Center):** Both export native `.svg`. Illustrator embeds `<metadata><x:xmpmeta><rdf:RDF>` (`xmp:CreatorTool`, `dc:format="image/svg+xml"`, and IPTC `DigitalSourceType` where present). Illustrator **<= 29.3** automatically attached Content Credentials to new AI exports (JPG, PNG, SVG); **29.4+** stopped auto-attaching new Content Credentials to freshly generated standalone AI assets while preserving imported credentials. | Exact `<metadata>` bytes from Firefly web SVG download vs Illustrator 29.3 and 29.4+ SVG exports (`firefly.adobe.com` was not signed in during the 2026-12-28 capture pass). |
| **Recraft** (V3 / V4 / V4.1 Vector, Higgsfield & Runware API) | Native editable `.svg` (`recraft-v3-svg`, `recraft_v4_1` `model_type="vector"`) | **Verified live (`higgsfield/recraft-v4-1-vector.svg`, 10,394 B):** Pure vector SVG (no embedded rasters) carrying a **valid signed C2PA Appendix A.3.3** `<metadata><c2pa:manifest>` right after `<svg>` with `xmlns:c2pa="http://c2pa.org/manifest"`, `claim_generator="recraft.ai"`, `c2pa-rs 0.91.11`, `c2pa.created`, `trainedAlgorithmicMedia`, `"Created by Recraft AI."`, and valid `assertion.dataHash.match`. On Runware, Recraft V4 Vector supports `contentMarking` = `"none"`, `"c2pa"`, or `"full"`, noting *"SVG has no pixels to watermark"*. | Direct `recraft.ai` web download (not signed in during capture pass) to confirm whether direct web exports match the signed API/Higgsfield A.3.3 manifest or arrive bare. |
| **Canva** (Magic Media / AI Vector / Vectorify) | Pro/Teams `.svg` export | **Verified (Canva docs + repo raster captures):** Canva is a C2PA member and signs Magic Media raster exports (`issuer="Canva"`, `trainedAlgorithmicMedia`). SVG export requires a paid tier; free-tier Pro element checkerboards are stock/asset protection (out of scope). | Canva Pro `.svg` export of a Magic Media / AI vector design (`canva.com` was not signed in during capture pass). |
| **Ideogram (Ideogram Vector), Kittl, Vectorizer.ai, QuiverAI** | Native vector generation or raster-to-SVG tracing | **Verified live (`higgsfield/ideogram-vector.svg`, 7,072 B):** Ideogram Vector via Higgsfield emits clean pure-vector SVG (`viewBox="0 0 2048 2048"`, `<linearGradient>`, `<radialGradient>`, `<path>`) with **no C2PA, no `<metadata>`, no comments, no `data-*` attributes, and no embedded rasters**. Ideogram raster outputs carry EXIF `Make="Ideogram AI"` and documented C2PA on supported raster routes. | Direct `ideogram.ai` web Vector download, plus Kittl, Vectorizer.ai, and QuiverAI `.svg` exports. |
| **OpenAI (GPT Image 2.6 Flare/Sunburst, ChatGPT / Code Interpreter)** | Native API `output_format="svg"` (`gpt-image-2.6-*` + `svg.model`) & Code Interpreter container downloads | **Verified live (`openai-api/gpt-image-2-6-flare.svg`, 3,478 B; `higgsfield/gpt-image-2-6.svg`, 5,130 B; `openai-api/code-interpreter-mug.svg`, 313 B):** OpenAI's native Images API SVG pipeline (`gpt-image-2.6-flare` with `svg.model="gpt-6.1-terra"`, plus Higgsfield `gpt_image_2_6` Sunburst) emits clean native `<svg>` with semantic `<title>` / `<desc>` and vector primitives, carrying **no C2PA, no `<metadata>`, no comments, and no embedded rasters**. Direct OpenAI Responses API Code Interpreter `.svg` container downloads also arrive **unsigned** (unlike Anthropic Claude Files). | Whether ChatGPT web UI "Download" adds any client-side wrapper beyond the API output. |
| **Open-weight vector models** (StarVector, OmniSVG, IconShop, SVGDreamer) | Autoregressive SVG code or differentiable curve optimization | **Verified (`arXiv:2312.11556`, `arXiv:2504.06263`):** StarVector (CodeLLM + vision encoder) and OmniSVG (Qwen-VL-based VLM trained on `MMSVG-2M`) emit plain SVG primitives (`<svg>`, `<path>`, basic shapes) with no built-in C2PA, XMP, or geometric watermarking modules. | Hosted third-party demos/APIs wrapping these models may inject platform metadata or comments; no native model watermark exists. |

---

## 3. Deep technical breakdown of SVG watermark and provenance mechanisms

### 3.1 C2PA 2.x specification for SVG (Appendix A.3.3 vs A.9)

Direct verification against the **C2PA Specification v2.4**
(`https://spec.c2pa.org/specifications/specifications/2.4/specs/C2PA_Specification.html`)
establishes two normative facts that directly affect `remove-ai-watermarks`:

1. **Appendix A.3.3 ("Embedding manifests into SVG") is the normative SVG
   embedding method**, not Appendix A.9:
   - The binary JUMBF Manifest Store is Base64-encoded inside a
     `<c2pa:manifest>` element nested inside the SVG `<metadata>` element.
   - The root `<svg>` element should declare
     `xmlns:c2pa="http://c2pa.org/manifest"`.
   - External manifests are noted as preferred for text/XML formats, while
     inline embedding is fully standardized:

   ```xml
   <?xml version="1.0" standalone="yes"?>
   <svg width="4in" height="3in" version="1.1"
        xmlns="http://www.w3.org/2000/svg"
        xmlns:c2pa="http://c2pa.org/manifest">
     <metadata>
       <c2pa:manifest>...Base64-encoded JUMBF Manifest Store...</c2pa:manifest>
     </metadata>
   </svg>
   ```

2. **Appendix A.9 explicitly excludes `image/svg+xml`**:
   - Verbatim from C2PA 2.4 Appendix A.9: *"The following media types are
     excluded because they have their own embedding methods: `image/svg+xml` -
     see Section A.3.3, 'Embedding manifests into SVG'."*
   - Supporting A.9 ASCII Armor in XML comments (already shipped in v0.94.7) is
     still useful defensively for non-conformant text wrappers, but **cannot
     substitute for A.3.3**.

3. **Reference SDK behavior (`contentauth/c2pa-rs`, `sdk/src/asset_handlers/svg_io.rs`)**:
   Verified directly from `c2pa-rs` source:
   - Maps extensions/MIME types `svg`, `application/svg+xml`, `image/svg+xml`.
   - Resolves XML namespaces strictly along the path
     `[http://www.w3.org/2000/svg:svg, http://www.w3.org/2000/svg:metadata, http://c2pa.org/manifest:manifest]`
     (handling prefixed forms such as `<svg:metadata>` and arbitrary prefixes
     bound to `http://c2pa.org/manifest`).
   - Rejects duplicate `<c2pa:manifest>` text payloads and validates data-hash
     exclusions over the exact base64 text span (specifically defending against
     shrunk-manifest markup injection inside the hash exclusion window).
   - Implements **`remove_c2pa`** via XML event streaming, dropping
     `<c2pa:manifest>` even when corrupt or duplicated.
   - Implements **`RemoteManifestUrl` / `WriteXmp`** by embedding an XMP
     processing instruction packet (`<?xpacket begin=... id="W5M0MpCehiHzreSzNTczkc9d"?> ... <?xpacket end="w"?>`)
     inside `<metadata>` (typically carrying `dcterms:provenance` pointing to
     the remote manifest URL).
   - **Important for this repository:** `c2pa-python>=0.38.0,<0.39` (which wraps
     `c2pa-rs`) is already a base dependency of `remove-ai-watermarks`, and
     `extract_c2pa_info()` **already parses A.3.3 `<c2pa:manifest>` SVGs**,
     but `metadata.py` and `text.py` bypass it for `.svg` files (see Section 5).

### 3.2 XMP, RDF, IPTC, TC260, and non-XMP XML provenance in SVG

SVG 1.1 and SVG 2 reserve `<metadata>` for machine-readable RDF/XML. In
practice, AI provenance inside `<metadata>` and surrounding markup can take
five forms:

1. **XMP / RDF packets** (`<x:xmpmeta xmlns:x="adobe:ns:meta/">` or bare
   `<rdf:RDF>`, optionally wrapped in `<?xpacket ...?>`):
   - **IPTC `DigitalSourceType`**:
     `Iptc4xmpExt:DigitalSourceType` (element or attribute) pointing to
     `http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia`,
     `compositeWithTrainedAlgorithmicMedia`, or `algorithmicallyEnhanced`.
   - **IPTC 2025.1 AI disclosure fields**:
     `Iptc4xmpExt:AISystemUsed`, `AISystemVersionUsed`, `AIPromptInformation`.
   - **Generator / tool stamps**: `xmp:CreatorTool` (e.g. Adobe Firefly /
     Illustrator), `dc:creator`, `dc:description`, `photoshop:Credit`.
   - **C2PA remote manifest references**: `dcterms:provenance` inside XMP.
   - **China TC260 AIGC label (`GB 45438-2025`)**: `TC260:AIGC` in XMP RDF
     (element or attribute form, matching the raster XMP serialization already
     parsed by `metadata.aigc_label`). Normative Annex E of `GB 45438-2025`
     defines the five required implicit-metadata fields (AIGC flag, producer
     name/code, production ID, propagator name/code, propagation ID); no wild
     Chinese AI SVG sample has yet been captured to confirm whether Chinese
     vector tools serialize `TC260:AIGC` as XMP or custom XML elements.
2. **XML comments (`<!-- ... -->`)**:
   - Export headers such as `<!-- Generator: Adobe Illustrator ... -->`,
     `<!-- Generated by ... -->`, or non-normative C2PA A.9 ASCII Armor blocks.
   - Caution: generic editor comments (e.g. `Adobe Illustrator`, `Inkscape`,
     `Figma`) identify a **vector editor**, not AI generation. Only explicit AI
     generator names or AI declarations should trigger an AI verdict; editor
     comments alone must stay neutral unless an AI signal is present.
3. **`<title>` and `<desc>` elements**:
   - Occasionally hold generator descriptions or prompts, but are primary W3C
     accessibility hooks read by screen readers. They must **not** be stripped
     unconditionally; only flag/strip when matching explicit AI provenance
     markers (or when the user opts into aggressive non-standard metadata
     removal).
4. **Custom namespaces and `data-*` attributes**:
   - Editor namespaces (`inkscape:*`, `sodipodi:*`, `i:*` Adobe Illustrator)
     are neutral authoring metadata.
   - Hypothesized AI-specific attributes (`data-generator`, `data-ai-model`,
     `data-prompt`, `data-seed`, `data-c2pa-*`) need real-world sample evidence
     before adding specific detectors to avoid false positives on web-app SVGs.
5. **Character-level steganography inside `<text>` / `<tspan>` / comments**:
   - `C2PATXT\0`, `VSRMark`, Unicode Tags (`U+E0000..U+E007F`), and zero-width
     steganography are already covered by `text.py` v0.94.7.

### 3.3 Embedded rasters inside SVG: metadata gaps and pixel-watermark limits

Hybrid SVGs, most prominently Google `gemini-nano-banana-3` `SVG_LAYERING`,
plus Canva/Illustrator exports that mix raster textures or shadows with vector
text, embed binary rasters via `data:image/...` URIs.

Two distinct gaps exist beyond v0.94.7:

1. **Unscanned embedded-raster carriers and formats**:
   - v0.94.7 (`_SVG_IMAGE_ELEMENT_RE` and `_SVG_DATA_URI_HREF_RE` in `text.py`)
     only scans `<image>` and `<feImage>` tags carrying `href` / `xlink:href`
     with MIME subtypes `jpeg|jpg|png|webp|gif`.
   - **Missed CSS and HTML-in-SVG carriers**:
     - `<style> .layer { background-image: url("data:image/png;base64,..."); } </style>`
     - Inline `style="background-image:url(data:image/jpeg;base64,...)"`
     - `<foreignObject>` containing `<img src="data:image/...">`
   - **Missed container formats**: `image/avif`, `image/heic`, `image/heif`,
     `image/jxl`, and `image/tiff` (plus nested `image/svg+xml`). Notably,
     `metadata.py` already implements lossless container stripping for AVIF,
     HEIF, and JXL, so extending `strip_raster_bytes_ai_metadata()` to those
     ISOBMFF/JXL formats reuses existing walkers.
2. **Pixel-level watermarks survive metadata stripping**:
   - Stripping C2PA/EXIF/XMP from an embedded base64 JPEG/PNG/WebP leaves any
     **pixel-level invisible watermark** (Google SynthID, Adobe TrustMark,
     Microsoft InvisMark, Meta Content Seal, open DWT-DCT) and any **visible
     corner logo** inside that embedded raster completely intact.
   - Equally important: C2PA 2.4 soft bindings (`c2pa.soft-binding`) recorded
     inside an embedded raster's manifest can still re-link the raster pixels
     to a remote manifest repository even after the manifest is stripped.
   - **Caveat gap in v0.94.7:** `identify_text()` currently attaches only
     `_STATISTICAL_SAMPLING_CAVEAT` (about LLM prose tokens) to SVG reports,
     giving users **no warning** that embedded raster layers may still carry
     SynthID or visible pixel marks after `metadata --remove`.
   - **Why automatic pixel regeneration of embedded rasters is non-trivial:**
     In `SVG_LAYERING` outputs, embedded rasters frequently carry RGBA alpha
     transparency or sit underneath aligned `<text>`/`<g>` overlays. Naive
     diffusion regeneration can alter alpha silhouettes, shift edges relative
     to sibling vector masks/`<clipPath>` elements, or destroy transparency.
     Any future optional pixel-cleaning mode for embedded SVG rasters must be
     explicitly opt-in, source-known-gated (matching project scope), and
     alpha-preserving.

### 3.4 Visible vector watermarks and scope boundaries

In vector space, a visible watermark is rendered from DOM primitives
(`<text>`, `<path>`, `<polygon>`, `<g>`, or `<use>`) rather than blended into
pixels. In principle, an isolated corner `<g>` or `<text>` AI badge could be
removed losslessly from the DOM without pixel inpainting; conversely, a mark
merged into background paths would require geometric clipping or mask erasure.

Two constraints govern this layer:

1. **Strict scope boundary ([`docs/legal-and-safety.md`](legal-and-safety.md)):**
   Only visible marks identifying **AI-generated content** (whether styled as a
   generator logo or explicit AI disclosure label) are in scope. Stock-agency
   tiled vector overlays (Shutterstock, Getty, Freepik, Vecteezy), Canva Pro
   unpaid-element checkerboards, and non-AI product branding are **out of
   scope** and must never be targeted.
2. **No confirmed production target yet:** No major production AI SVG generator
   is currently verified to stamp a dedicated visible vector AI watermark onto
   native `.svg` exports. Do not build speculative DOM-removal heuristics until
   real samples confirm a specific AI badge structure.

### 3.5 Invisible geometric, structural, and rendering-aware vector watermarking

**Status as of 2026-12: academic literature only, zero confirmed production
deployments by commercial or open-weight AI SVG generators.**

Academic literature splits invisible vector watermarking into five families:

1. **Spatial / coordinate & Bézier control-point perturbation:**
   - *Ohbuchi, Ueda & Endoh (IEEE ICME 2002)*, *"Robust Watermarking of Vector
     Digital Maps"*: adaptively partitions 2D vector space and displaces vertex
     set centroids to survive similarity transforms and modest noise.
   - *Voigt & Busch (SPIE 2002 / 2005)*, *"Watermarking 2D-vector data for
     geographical information systems"* (and reversible high-capacity
     extensions): embeds bits in integer-DCT coefficients or tolerance-bounded
     coordinate LSBs of 2D point sequences.
   - *Path / Bézier LSB quantization*: encodes bits in low-order decimal digits
     of SVG `<path d="...">` coordinates (`M`, `L`, `C`, `Q`, `S`) or
     `<polygon points="...">` control points. Fragile to coordinate rounding
     (e.g., SVGO `convertPathData` / `cleanupNumericValues`), path
     simplification, or re-serialization.
2. **Transform-domain geometric invariants:**
   - *Solachidis & Pitas (IEEE 2001)*, *"Watermarking polygonal lines using
     Fourier descriptors"*: modulates magnitudes of complex Fourier descriptors
     of closed/open polygonal contours for invariance to rotation, scaling, and
     translation.
3. **Differentiable-rendering / neural vector & font watermarking:**
   - *DeepMorph* (Rasmussen et al., 2020, `arXiv:2011.09783`), *"DeepMorph: A
     System for Hiding Bitstrings in Morphable Vector Drawings"*: jointly
     trains an encoder/decoder with a differentiable soft rasterizer to perturb
     SVG primitives (lines, circles, curves) so embedded bitstrings survive
     rasterization, printing, and camera capture.
   - *FontGuard* (Wong et al., 2025, `arXiv:2504.03128`), *"FontGuard: A
     Robust Font Watermarking Approach Leveraging Deep Font Knowledge"*:
     perturbs vector glyph / font-style representations to survive cross-media
     and social-network distortion.
4. **Zero-watermarking (feature-registration schemes):**
   - Extracts invariant intrinsic features (stroke-width distributions,
     path-length ratios, vertex-angle statistics, or topological neighborhood
     counts) and binds them via XOR/scrambling to a watermark stored in an
     external registry, leaving the SVG file **completely unmodified**. Like
     C2PA perceptual soft-binding fingerprints, zero-watermarks cannot be
     "detected" locally inside the file and cannot be invalidated without
     meaningful structural/visual modification.
5. **Syntactic / XML-domain steganography & LLM code-rendering provenance:**
   - Encodes bits in non-visual XML properties: element/attribute ordering,
     insignificant whitespace, synthetic `id` tokens, zero-opacity
     (`opacity="0"`, `fill-opacity="0"`) or zero-stroke (`stroke-width="0"`)
     decoy shapes, off-canvas primitives, or degenerate zero-length path
     segments.
   - *Rethinking Visual Provenance* (`arXiv:2610.08137`, 2026-10) formalizes
     the split between **direct visual generation** and **LLM-driven code
     rendering** (including SVG): source-domain markers (comments, syntax,
     token choices) vanish upon SVG-to-PNG rasterization, whereas
     rendering-aware markers (color choices, geometry perturbations) cross the
     rasterization boundary.

**Operational takeaway:** Because no production AI SVG generator is confirmed
to deploy geometric or XML-steganographic watermarking, and because perturbing
or rounding coordinates risks distorting technical diagrams, icons, and fonts,
`remove-ai-watermarks` should **not** run automatic geometry perturbation or
aggressive path simplification. (Users who want canonicalized/minified SVG
source can already run SVGO explicitly.)

---

## 4. Audit of open-source standards and scrubbing tools

| Tool / Standard | Language / Status (verified 2026-12) | What it handles for SVG | Limitations for AI provenance |
| --- | --- | --- | --- |
| **C2PA Spec v2.4** (`spec.c2pa.org`) | Open standard (April 2026) | Normative SVG embedding in **Appendix A.3.3** (`<metadata><c2pa:manifest>`), XMP remote manifests, explicitly excludes `image/svg+xml` from Appendix A.9. | Specification only; does not cover vendor-proprietary XML comments or embedded base64 raster stripping. |
| **`c2pa-rs` / `c2pa-python`** (`contentauth/c2pa-rs`, `svg_io.rs`) | Rust + Python bindings (active; already a base dep of `remove-ai-watermarks`) | Full `SvgIO` reader, writer, patcher, **`remove_c2pa`**, and `WriteXmp` (`<?xpacket?>`) for `image/svg+xml`. | Does not strip XMP IPTC/TC260/generator tags, XML comments, or embedded base64 raster metadata. |
| **ExifTool** (`exiftool.org`) | Perl (active) | Reads XMP and read-only `XMP-svg` structural tags. | **Read-only (`R`) for SVG** (verified directly in ExifTool's supported-formats table); cannot write or strip SVG files. |
| **SVGO** (`svg/svgo`) | Node.js (active; last push 2026-12) | `preset-default` strips `<metadata>`, comments, editor namespaces, `<desc>`, hidden elements, unused defs, and rounds coordinates (`cleanupNumericValues`, `convertPathData`). | External Node.js dependency; strips **all** `<metadata>`/`<desc>`/comments indiscriminately (breaks `keep_standard=True` and accessibility `<desc>`), does **not** report C2PA/AI attribution, and **leaves C2PA/EXIF inside embedded base64 rasters untouched**. |
| **Scour** (`scour-project/scour`) | Python (low activity; last push 2024-08) | `--remove-metadata`, comment stripping, XML prolog stripping. | Indiscriminate metadata drop; no C2PA inspection; does not scrub embedded base64 rasters. |
| **svgcleaner** (`RazrFalcon/svgcleaner`) | Rust (**archived** 2021-10) | Legacy SVG optimizer. | Unmaintained; not suitable as a dependency. |
| **Inkscape CLI** (`--export-plain-svg`) | C++ desktop app | Strips `inkscape:` / `sodipodi:` editor tags. | Heavy external app; not an AI provenance inspector; does not strip embedded raster C2PA. |

---

## 5. Gap analysis against `remove-ai-watermarks` v0.94.7

### 5.1 Live capture verification matrix in v0.94.7 (2026-12-28)

Every capture row below was generated live on 2026-12-28, stored byte-for-byte
in [`data/captures/2026-12-svg/`](../data/captures/2026-12-svg/manifest.csv), and tested
directly against `remove-ai-watermarks` v0.94.7 and ExifTool 13.68:

| Live Capture (`data/captures/2026-12-svg/`) | Bytes / SHA-256 prefix | Observed Provenance Wire Format | Python `identify()` | `identify_text()` / CLI `identify` | `has_ai_metadata()` / `metadata --remove` |
| --- | --- | --- | --- | --- | --- |
| `higgsfield/recraft-v4-1-vector.svg` | 10,394 B / `4ef73a81fe74` | **C2PA A.3.3** `<metadata><c2pa:manifest>` at top (`recraft.ai`, `trainedAlgorithmicMedia`, valid hash) | **`True` (`Recraft`)** | **BLIND (`None`, `()`)** | **BLIND (`False`, untouched)** |
| `claude-web/sonnet-5-6-artifact-coffee-mug.svg` | 8,972 B / `84cf876ea6ba` | **C2PA 2.4 A.3.3** `<metadata><c2pa:manifest>` at **end** (`Anthropic Files 1.0.0`, neutral signer, valid hash) | `None` (`Anthropic Claude (C2PA signer)`) | **BLIND (`None`, `()`)** | **BLIND (`False`, untouched)** |
| `gemini-api/nano-banana-3-svg-layering.svg` | 11,580,859 B / `88b3b04461a9` | **2 embedded rasters** (1752x2336 RGBA PNG + RGB JPEG) with valid Google LLC C2PA + SynthID provenance; **foreground RGBA PNG confirmed `detected` on `gemini-web` SynthID oracle after C2PA strip** (upload SHA-256 `a58884cc41f9...`; beige backdrop JPEG `577ae4f3293f...` returned `indeterminate`) | **BLIND (`None`, `[]`)** | **`True` (`Google`)**, `svg_embedded_raster_metadata` | **`True`**, strips embedded C2PA (**pixel SynthID survives**) |
| `higgsfield/nano-banana-3.svg` | 2,302,993 B / `c05763c845f7` | Re-serialized `<ns0:svg>` + inlined TTF `@font-face` + **2 embedded rasters** (1024x1024 RGBA PNG + RGB JPEG) with valid Google LLC C2PA + SynthID; `c2pa-rs 0.91` fails to parse `<ns0:svg>` | **BLIND (`None`, `[]`)** | **`True` (`Google`)**, `svg_embedded_raster_metadata` | **`True`**, strips embedded C2PA (**pixel SynthID survives**) |
| `openai-api/gpt-image-2-6-flare.svg` | 3,478 B / `c44a875185f9` | Bare native SVG (`<title>`, `<desc>`, vector paths; no C2PA/XMP/comments) | `None` | `None` | `False` |
| `higgsfield/gpt-image-2-6.svg` | 5,130 B / `3d90ba76ca35` | Bare native SVG (`<title>`, gradients, paths; no C2PA/XMP/comments) | `None` | `None` | `False` |
| `openai-api/code-interpreter-mug.svg` | 313 B / `8ccf7c7cf5f4` | Bare Python-written SVG (unsigned container download) | `None` | `None` | `False` |
| `higgsfield/ideogram-vector.svg` | 7,072 B / `e845c9ad3912` | Bare native SVG (gradients + paths; no C2PA/XMP/comments) | `None` | `None` | `False` |

Additional synthetic-probe gaps verified in v0.94.7:

- **CSS `url(data:image/...)` / `<foreignObject><img>` / AVIF, HEIF, JXL data URIs:** blind across both `identify()` and `identify_text()`.
- **`<metadata>` XMP / RDF / IPTC / TC260 / `CreatorTool` / `<?xpacket?>` remote manifest:** partially detected by `identify()` via raw-byte `scan_head()` only within the first 1 MiB (`_SCAN_BYTES`); completely blind in `identify_text()`, `has_ai_metadata()`, and `remove_ai_metadata()`.
- **C2PA A.9 ASCII Armor & Unicode stego:** handled by `identify_text()` / `metadata.py`; blind in Python `identify()`.
- **Namespaced `<ns0:svg>` root tags (observed live in `higgsfield/nano-banana-3.svg`):** `c2pa-rs 0.91` rejects `<ns0:svg>` as `invalid tag structure: root element must be "svg", found "ns0:svg"`, so our A.3.3 parser and stripper must handle arbitrary namespace prefixes on `<svg>`, `<metadata>`, and `<c2pa:manifest>` rather than relying exclusively on `c2pa-python` for location/removal.

### 5.2 Architectural root causes in v0.94.7

1. **Split-brain routing between `identify.py`, `metadata.py`, and `text.py`**:
   - CLI `cmd_identify` (`cli.py:3329`) routes `.svg` (via `TEXT_EXTENSIONS`)
     to `identify_text()`, and `metadata.py` (`has_ai_metadata`,
     `get_ai_metadata`, `remove_ai_metadata`) also delegates `.svg` to
     `text.py`.
   - Meanwhile, Python API `identify(Path("file.svg"))` (`identify.py:1832`)
     runs `extract_provenance_evidence()`, which calls `extract_c2pa_info()`
     (succeeding on C2PA A.3.3 via `c2pa-python`!) and raw-byte `scan_head()`
     (succeeding on IPTC/TC260 in the first 1 MiB!), **but completely ignores
     the `svg_embedded_raster` / `c2pa_*` markers returned by
     `get_ai_metadata()`** and then fails to decode pixels.
   - Result: **no single entry point in v0.94.7 handles both C2PA A.3.3 SVGs
     and Gemini `SVG_LAYERING` hybrid SVGs!**
2. **No C2PA Appendix A.3.3 (`<metadata><c2pa:manifest>`) parser or stripper in
   the SVG/text path**:
   - `text.py` handles A.7 (HTML), A.8 (`C2PATXT\0`), and A.9 (ASCII Armor),
     leaving a blind spot on the **actual normative SVG C2PA format** used by
     Anthropic Claude Files, Runware/Recraft, Adobe Illustrator <= 29.3, and
     `c2patool`.
3. **No structured XML `<metadata>` XMP/IPTC/TC260/remote-C2PA scrubber**:
   - Even if XMP `trainedAlgorithmicMedia` or `xmp:CreatorTool` is detected by
     `identify()`, `remove_ai_metadata()` on `.svg` never inspects or strips
     `<metadata>` XMP packets.
4. **Hardcoded `<image>`/`<feImage>` + 4-format whitelist for embedded rasters**:
   - `_SVG_IMAGE_ELEMENT_RE` misses CSS `url(data:image/...)` and
     `<foreignObject>` `<img>`.
   - `_SVG_DATA_URI_HREF_RE` and `metadata.strip_raster_bytes_ai_metadata()`
     only accept `jpeg`/`png`/`webp`/`gif`, omitting `avif`/`heic`/`heif`/`jxl`
     even though `metadata.py` already strips those ISOBMFF/JXL containers
     losslessly.
5. **Secondary surface gaps**:
   - `forensic_metadata.py` (`SUPPORTED_EXTENSIONS`) does not include `.svg`.
   - `cli.py` `cmd_all` routes `.svg` to `cmd_text_all` (`invisible=True` when
     `--force` is set); `_BLOCK_SPAN_RE` in `text.py` locks `<svg>...</svg>`
     verbatim, so prose regeneration is a no-op on standalone SVGs, which is
     safe but could surprise users expecting pixel cleaning on embedded rasters
     if no caveat is printed.
   - `identify_text()` lacks an embedded-raster pixel-watermark caveat when
     embedded rasters are found (or even when any clean-metadata raster is
     embedded inside an AI-attributed SVG).

---

## 6. Implementation status (P0-P2 shipped) and deferred items

**Implemented in this branch** (`src/remove_ai_watermarks/_internal/svg.py`,
wired into `text.py`, `metadata.py`, `identify.py`, and `forensic_metadata.py`,
covered by `tests/test_svg_provenance.py`):

### P0 (Done) - Unify SVG provenance inspection & add C2PA Appendix A.3.3 support
1. **Extract a dedicated internal SVG provenance helper** (e.g.
   `src/remove_ai_watermarks/_internal/svg.py`, zero ML/pixel deps, stdlib
   XML/regex + existing `c2pa` / `metadata` helpers) called by `text.py`,
   `metadata.py`, and `identify.py`.
2. **Detect and losslessly strip C2PA Appendix A.3.3 (`<metadata><c2pa:manifest>`)**:
   - On file-backed paths, validate via `extract_c2pa_info()` (`c2pa-python`
     `SvgIO`) first so full cryptographic signature, integrity, and trust status
     are preserved; fall back to base64-decoded JUMBF via `parse_c2pa_chunk()`
     for in-memory SVG strings (`identify_text(svg_str)`) or malformed/partial
     manifests.
   - Respect neutral C2PA transport signers (e.g., `Anthropic Claude (C2PA
     signer)` / `com.anthropic.claude.provided`): surface as removable C2PA
     metadata without false-flagging `is_ai_generated=True` unless an AI
     source assertion is present (matching existing audio/image behavior in
     `c2pa.py`).
   - Strip `<c2pa:manifest>` (including arbitrary namespace prefixes bound to
     `http://c2pa.org/manifest`, duplicate or corrupt elements, empty leftover
     `<metadata></metadata>`, and unused `xmlns:c2pa` declarations) while
     preserving newlines (LF/CRLF) and untouched vector markup.
   - Strip XMP `<?xpacket?>` C2PA remote manifest pointers (`dcterms:provenance`)
     written by `c2pa-rs` `SvgIO::write_xmp`.
3. **Unify Python `identify(Path("file.svg"))` and CLI `identify`**:
   - Eliminate the split-brain gap: `identify(Path("file.svg"))` should surface
     all deterministic SVG provenance (C2PA A.3.3, embedded raster C2PA/AI
     metadata, `<metadata>` XMP/IPTC/TC260, A.9 ASCII Armor, stego) instead of
     returning empty on hybrid SVGs or emitting "pixels could not be decoded"
     as an error-like raster caveat.
   - Ensure `has_ai_metadata`, `get_ai_metadata`, `strip_and_verify`, and
     `identify_text` share the exact same SVG detection and fail-closed
     post-strip verification contract.

### P1 (Done) - Surgical `<metadata>` XMP / IPTC / TC260 / generator inspection & stripping
1. Parse `<metadata>` blocks (handling `<x:xmpmeta>`, `<rdf:RDF>`, and
   `<?xpacket?>`) to detect:
   - IPTC `DigitalSourceType` (`trainedAlgorithmicMedia`,
     `compositeWithTrainedAlgorithmicMedia`, `algorithmicallyEnhanced`),
   - IPTC 2025.1 AI disclosure fields (`AISystemUsed`, `AISystemVersionUsed`,
     `AIPromptInformation`),
   - XMP AI generator tags (`xmp:CreatorTool`, `dc:creator`, `dc:description`,
     `photoshop:Credit` matching the existing `AI_GENERATOR_TOKENS` /
     `exif_generator` rules, without flagging neutral editors like plain
     Illustrator/Inkscape/Figma),
   - China TC260 `AIGC` labels (`TC260:AIGC` element/attribute form).
2. Implement surgical stripping under `keep_standard=True` (remove AI
   declarations and empty wrapper elements while retaining non-AI Dublin Core /
   copyright / author fields and never touching accessibility `<title>` /
   `<desc>` unless they contain an explicit AI declaration). Under
   `keep_standard=False`, drop the entire `<metadata>` block and AI-matching
   comments.
3. Add AI-specific XML comment detection **only** for confirmed AI generator
   patterns (grounded in samples from Section 7), keeping neutral editor
   comments intact.

### P2 (Done) - Expand embedded-raster coverage & add explicit pixel-watermark caveats
1. Extend embedded base64 raster scanning beyond `<image>` / `<feImage>`:
   - CSS `url(data:image/...;base64,...)` inside `<style>` blocks and inline
     `style="..."` attributes,
   - `<foreignObject>` `<img src="data:image/...;base64,...">`,
   - Optional single-level recursion for nested `data:image/svg+xml;base64,...`.
2. Extend `strip_raster_bytes_ai_metadata()` and the SVG data-URI matcher to
   include `image/avif`, `image/heic`, `image/heif`, and `image/jxl` (reusing
   existing lossless ISOBMFF/JXL walkers in `metadata.py`), plus `image/tiff`.
3. Add a dedicated **embedded-raster pixel-watermark caveat** whenever an SVG
   contains embedded rasters (especially when AI provenance or SynthID/soft
   binding is declared): explicitly state that metadata removal does not remove
   invisible pixel watermarks (SynthID, TrustMark, InvisMark) or visible pixel
   marks inside embedded raster layers.
4. Add `.svg` metadata extraction support to `forensic_metadata.py` (portable
   records).

### P3 (Done for embedded-raster pixel cleaning) and remaining deferred items
- **Embedded-raster pixel cleaning inside SVG (Done)**:
  `remove_all()` / `all`, `visible`, and `invisible` on `.svg` extract
  embedded base64 rasters (`<image>`, `<feImage>`, CSS `url(...)`,
  `<foreignObject><img>`, and single-level nested `svg+xml`, skipping
  multi-frame animated GIFs), run visible-mark removal and/or diffusion pixel
  regeneration with a single shared `InvisibleEngine` per SVG (preserving
  RGBA alpha, exact pixel dimensions, and untouched layers byte-for-byte),
  re-embed cleaned layers in place without altering surrounding vector/text
  markup, and finish with fail-closed SVG + raster metadata stripping. Pure
  vector SVGs skip pixel stages without requiring `cv2` or CUDA.
- **Visible vector AI badge removal (Deferred)**: defer until a live sample
  confirms a production AI generator stamping an in-scope visible vector AI
  watermark.
- **Explicit non-goals**:
  - Do **not** implement speculative coordinate perturbation / rounding / path
    rewriting for unconfirmed invisible geometric watermarks.
  - Do **not** target stock-agency, marketplace, or Canva Pro unpaid-element
    vector watermarks (`docs/legal-and-safety.md`).

---

## 7. Capture status and remaining live SVG samples

### Completed live captures (2026-12-28, stored in [`data/captures/2026-12-svg/`](../data/captures/2026-12-svg/manifest.csv))

1. **Google Gemini `gemini-nano-banana-3` `SVG_LAYERING` (direct API + Higgsfield):** Captured both direct API (`11.58 MB`) and Higgsfield (`2.30 MB`, `<ns0:svg>`). Confirmed embedded RGBA PNG + RGB JPEG C2PA/SynthID, and empirically verified via `gemini-web` SynthID Detector that pixel-level SynthID survives C2PA stripping on the transparent foreground RGBA PNG (`detected`; smooth beige backdrop JPEG returned `indeterminate`).
2. **Anthropic Claude (`claude.ai` Sonnet 5.6 Artifact "Download as SVG"):** Captured (`8,972 B`). Confirmed valid C2PA 2.4 Appendix A.3.3 `<metadata><c2pa:manifest>` appended at the end of the SVG (`Anthropic Files 1.0.0`, neutral signer `com.anthropic.claude.provided`).
3. **Recraft V4.1 Vector (`recraft_v4_1`, `model_type="vector"` via Higgsfield):** Captured (`10,394 B`). Confirmed valid C2PA Appendix A.3.3 `<metadata><c2pa:manifest>` at the top of the SVG (`recraft.ai`, `trainedAlgorithmicMedia`, `c2pa-rs 0.91.11`).
4. **OpenAI GPT Image 2.6 (`gpt-image-2.6-flare` direct API, `gpt_image_2_6` via Higgsfield) & Code Interpreter (`gpt-5.4-mini` container file):** Captured all three (`3,478 B`, `5,130 B`, `313 B`). Confirmed bare native SVGs with no C2PA, `<metadata>`, comments, or embedded rasters.
5. **Ideogram Vector (`ideogram_vector` via Higgsfield):** Captured (`7,072 B`). Confirmed bare native SVG with no C2PA, `<metadata>`, comments, or embedded rasters.

### Remaining captures (blocked on account sign-in; optional for P1)

P0 implementation is **unblocked** by the captures above (real C2PA A.3.3 files from Recraft and Anthropic plus real hybrid `SVG_LAYERING` files from Google/Higgsfield are now on disk). The remaining captures only refine P1 XMP/editor-specific edge cases and require signed-in sessions not active in Chrome on 2026-12-28:

1. **Adobe Firefly (web Text to Vector) & Adobe Illustrator `.svg`:** Confirm exact `<metadata><x:xmpmeta><rdf:RDF>` / `<?xpacket?>` / `DigitalSourceType` / `<c2pa:manifest>` serialization (`firefly.adobe.com` prompted for sign-in).
2. **Canva Pro Magic Media / AI Vector `.svg`:** Confirm whether Canva Pro exports carry C2PA A.3.3, XMP, or embedded rasters (`canva.com` was signed out).
3. **Direct `recraft.ai` web download & Kittl / Vectorizer.ai / QuiverAI `.svg`:** Confirm whether direct web exports differ from hosted API/Higgsfield outputs (`recraft.ai` prompted for sign-in).

---

## 8. Primary references

- Coalition for Content Provenance and Authenticity (C2PA). *C2PA Technical
  Specification v2.4*, Section A.3.3 ("Embedding manifests into SVG") and
  Appendix A.9 ("Embedding manifests into structured text", `image/svg+xml`
  exclusion):
  <https://spec.c2pa.org/specifications/specifications/2.4/specs/C2PA_Specification.html>
- Content Authenticity Initiative (`contentauth/c2pa-rs`). `SvgIO` reference
  implementation (`sdk/src/asset_handlers/svg_io.rs`):
  <https://github.com/contentauth/c2pa-rs/blob/main/sdk/src/asset_handlers/svg_io.rs>
- Anthropic. Content Credentials / C2PA file provenance documentation (including
  `.svg` support and `com.anthropic.claude.provided` action).
- Adobe Help Center. *Common questions about generative AI features in Adobe
  Illustrator* (Content Credentials in Illustrator <= 29.3 vs 29.4+, JPG/PNG/SVG):
  <https://helpx.adobe.com/illustrator/using/generative-ai-faq.html>
- Adobe Help Center. *Generate vectors using text prompts in Firefly*:
  <https://helpx.adobe.com/firefly/using/generate-vectors.html>
- Google Gemini API documentation. *Nano Banana 3 / `SVG_LAYERING`* layered
  editable SVG generation.
- Runware API documentation. Recraft V4 Vector `contentMarking` (`none`,
  `c2pa`, `full`: *"SVG has no pixels to watermark"*).
- ExifTool (Phil Harvey). Supported file types table (`SVG` read-only `R`):
  <https://exiftool.org/>
- SVGO (`svg/svgo`). Default optimization preset (`plugins/preset-default.js`):
  <https://github.com/svg/svgo>
- Rodriguez, J. A. et al. (2023/2025). *StarVector: Generating Scalable Vector
  Graphics Code from Images and Text*. `arXiv:2312.11556`:
  <https://arxiv.org/abs/2312.11556>
- Yang, Y. et al. (2025). *OmniSVG: A Unified Scalable Vector Graphics
  Generation Model*. `arXiv:2504.06263`:
  <https://arxiv.org/abs/2504.06263>
- *Rethinking Visual Provenance: Detection and Watermarking Across Direct Visual
  Generation and LLM-Driven Code Rendering* (2026). `arXiv:2610.08137`:
  <https://arxiv.org/abs/2610.08137>
- Rasmussen, S., Noe, K. Ø., Hjermitslev, O. G. & Pedersen, H. (2020).
  *DeepMorph: A System for Hiding Bitstrings in Morphable Vector Drawings*.
  `arXiv:2011.09783`:
  <https://arxiv.org/abs/2011.09783>
- Wong, K. et al. (2025). *FontGuard: A Robust Font Watermarking Approach
  Leveraging Deep Font Knowledge*. `arXiv:2504.03128`:
  <https://arxiv.org/abs/2504.03128>
- Ohbuchi, R., Ueda, H. & Endoh, S. (2002). *Robust Watermarking of Vector
  Digital Maps*. Proc. IEEE ICME 2002.
- Solachidis, V. & Pitas, I. (2001). *Watermarking polygonal lines using Fourier
  descriptors*. IEEE.
- Voigt, M. & Busch, C. (2002/2005). *Watermarking 2D-vector data for
  geographical information systems* (SPIE Vol. 4675, 2002) and *High-capacity
  reversible watermarking for 2D vector data* (SPIE Vol. 5681, 2005).
- China National Standard `GB 45438-2025` (*Cybersecurity Technology - Labeling
  Method for Content Generated by Artificial Intelligence*, Normative Annex E):
  <https://www.tc260.org.cn/upload/2025-03-15/1742009439794081593.pdf>
