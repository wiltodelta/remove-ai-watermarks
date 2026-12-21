"""Registries shared by metadata extraction and provenance classification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

from remove_ai_watermarks._internal._generated_c2pa_soft_bindings import C2PA_SOFT_BINDING_ROWS

AudioScheme = Literal["audioseal", "wavmark", "perth", "silentcipher", "all", "auto"]
AudioProfile = Literal["spectral", "encodec", "combined", "dac", "snac"]
AudioMethod = Literal["auto", "spectral", "encodec", "combined", "dac", "snac"]
AudioVendor = Literal[
    "auto",
    "google",
    "producer",
    "elevenlabs",
    "suno",
    "udio",
    "openai",
    "cartesia",
    "meta",
    "resemble",
    "microsoft",
    "mirelo",
    "inworld",
    "bytedance",
    "amazon",
    "xai",
    "alibaba",
    "minimax",
]
AUDIO_VENDORS: tuple[AudioVendor, ...] = get_args(AudioVendor)
AUDIO_SCHEMES: tuple[AudioScheme, ...] = (
    "audioseal",
    "wavmark",
    "perth",
    "silentcipher",
    "all",
    "auto",
)
AUDIO_PROFILES: tuple[AudioProfile, ...] = (
    "spectral",
    "encodec",
    "combined",
    "dac",
    "snac",
)
AUDIO_METHODS: tuple[AudioMethod, ...] = ("auto", *AUDIO_PROFILES)
AudioDevice = Literal["auto", "cpu", "mps", "cuda"]
AUDIO_VOCODER_DEVICES: tuple[AudioDevice, ...] = ("auto", "cpu", "mps", "cuda")
AUDIO_BANDWIDTHS_KBPS: tuple[int, ...] = (6, 12, 24)
AUDIO_EXTENSIONS: tuple[str, ...] = (".wav", ".flac", ".mp3", ".m4a", ".ogg", ".oga", ".opus", ".aac", ".mka")
AUDIO_OUTPUT_EXTENSIONS: tuple[str, ...] = AUDIO_EXTENSIONS
AUDIO_OPUS_EXTENSIONS: frozenset[str] = frozenset({".ogg", ".oga", ".opus"})
AUDIO_LOSSY_OUTPUT_EXTENSIONS: frozenset[str] = frozenset({".mp3", ".m4a", *AUDIO_OPUS_EXTENSIONS, ".aac"})

ISOBMFF_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".m4v"})
VIDEO_EXTENSIONS: frozenset[str] = frozenset({*ISOBMFF_VIDEO_EXTENSIONS, ".mkv", ".webm", ".avi", ".flv"})

WanProfile = Literal["wan21-synthid", "wan21-seedance"]
WAN_PROFILES: tuple[WanProfile, ...] = get_args(WanProfile)
WanExperimentalProfile = Literal[
    "wan21-synthid",
    "wan21-seedance",
    "wan21-synthid-experimental",
    "wan21-seedance-experimental",
]
WAN_EXPERIMENTAL_PROFILES: tuple[WanExperimentalProfile, ...] = get_args(WanExperimentalProfile)
WAN_SUPPORTED_EXTENSIONS: frozenset[str] = VIDEO_EXTENSIONS
VideoInvisibleProfile = Literal[
    "auto",
    "synthid",
    "seedance",
    "wan21-synthid",
    "wan21-seedance",
    "seedance-experimental",
    "wan21-synthid-experimental",
    "wan21-seedance-experimental",
]
VIDEO_INVISIBLE_PROFILES: tuple[str, ...] = ("auto", "synthid", "seedance", *WAN_PROFILES)
VIDEO_VISIBLE_MARKS: tuple[str, ...] = (
    "sora",
    "veo",
    "dreamina",
    "jimeng",
    "jimeng_pill",
    "seedance",
    "doubao",
    "dola",
    "hailuo",
    "vidu",
    "wan",
    "qwen",
    "yuanbao",
    "baidu",
    "runninghub",
    "microsoft",
    "pixverse",
    "luma",
    "heygen",
    "sync_labs",
    "tiktok_ai",
    "runway",
    "higgsfield",
    "generic_ai_label",
    "kling",
)
VIDEO_PROFILE_ALIASES: dict[str, str] = {
    "seedance-experimental": "seedance",
    "wan21-synthid-experimental": "wan21-synthid",
    "wan21-seedance-experimental": "wan21-seedance",
}
VideoEncoder = Literal["software", "auto", "videotoolbox", "nvenc"]
VIDEO_ENCODERS: tuple[VideoEncoder, ...] = get_args(VideoEncoder)
AllPreset = Literal["lossless-fast", "balanced", "deep-clean"]
ALL_PRESETS: tuple[AllPreset, ...] = get_args(AllPreset)

DEFAULT_VIDEO_MESSAGE_LONG_SIDE = 512
VIDEO_MESSAGE_SCHEMES: tuple[Literal["videoseal", "pixelseal", "chunkyseal"], ...] = (
    "videoseal",
    "pixelseal",
    "chunkyseal",
)
VIDEO_MESSAGE_METHODS: tuple[Literal["auto", "codec", "vae"], ...] = ("auto", "codec", "vae")
VIDEO_MESSAGE_DEVICES: tuple[Literal["auto", "cpu", "cuda", "mps"], ...] = ("auto", "cpu", "cuda", "mps")


def _tokens(value: str) -> tuple[str, ...]:
    return tuple(value.split("|"))


JPEG_SUFFIXES = frozenset(_tokens(".jpg|.jpeg|.jpe|.jfif"))
SUPPORTED_FORMATS = JPEG_SUFFIXES | frozenset(_tokens(".png|.webp|.heic|.heif|.avif"))
AI_METADATA_KEYS = _tokens(
    "parameters|postprocessing|extras|workflow|prompt|Dream|SD:mode|StableDiffusionVersion|"
    "generation_time|Model|Model hash|Seed"
)
AI_KEYWORDS = _tokens(
    "prompt|negative_prompt|sampler|cfg_scale|lora|diffusion|comfy|midjourney|dall-e|dalle|imagen|firefly|c2pa|chatgpt|gpt-4|sora|openai|truepic|stable_diffusion|invokeai"
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
C2PA_CHUNK_TYPE = b"caBX"
PNG_METADATA_CHUNKS = frozenset({b"tEXt", b"iTXt", b"zTXt", b"eXIf", b"iCCP"})
RIFF_METADATA_CHUNKS = frozenset({b"EXIF", b"XMP ", b"ICCP", b"C2PA"})
RIFF_CODED_IMAGE_CHUNKS = frozenset({b"VP8 ", b"VP8L", b"ALPH", b"ANMF"})
C2PA_SIGNATURES = tuple(
    token.encode() for token in _tokens("c2pa|C2PA|jumb|jumd|JUMBF|jumbf|cbor|contentcreds|digid|assertions|manifest")
)


@dataclass(frozen=True, slots=True)
class C2paAiVendor:
    """One C2PA identity and its AI-product or neutral-signer attribution."""

    issuer: bytes
    org: str
    platform: str | None
    needle: str | None
    synthid: bool = False
    asserts_ai: bool = False
    synthid_requires_watermark_action: bool = False
    signer_platform: str | None = None
    raw_signer_platforms: tuple[tuple[bytes, str], ...] = ()
    # False for a re-signing service: its claim-generator name never names the platform.
    generator_names_platform: bool = True


def _vendor(
    issuer: bytes | str,
    org: str,
    platform: str | None,
    needle: str | None,
    *,
    synthid: bool = False,
    asserts_ai: bool = False,
    synthid_requires_watermark_action: bool = False,
    signer_platform: str | None = None,
    raw_signer_platforms: tuple[tuple[bytes, str], ...] = (),
    generator_names_platform: bool = True,
) -> C2paAiVendor:
    token = issuer.encode() if isinstance(issuer, str) else issuer
    return C2paAiVendor(
        token,
        org,
        platform,
        needle,
        synthid=synthid,
        asserts_ai=asserts_ai,
        synthid_requires_watermark_action=synthid_requires_watermark_action,
        signer_platform=signer_platform,
        raw_signer_platforms=raw_signer_platforms,
        generator_names_platform=generator_names_platform,
    )


GOOGLE_FLOW_MUSIC_PLATFORM = "Google Flow Music"


def watermark_platform_text(platform: str | None) -> str:
    """Lowercased platform label for watermark inference; empty when it implies no mark.

    Google Flow Music names Google as its vendor, but a music product is no evidence
    of a Gemini sparkle or of video SynthID.
    """
    return "" if platform is None or platform == GOOGLE_FLOW_MUSIC_PLATFORM else platform.lower()


# Order is product priority when a manifest mentions more than one organization.
C2PA_AI_VENDORS: tuple[C2paAiVendor, ...] = (
    _vendor(b"Microsoft", "Microsoft", "Microsoft (Copilot / Designer)", "Microsoft"),
    _vendor(b"Adobe", "Adobe", "Adobe Firefly", "Adobe"),
    _vendor(
        b"OpenAI",
        "OpenAI",
        "OpenAI (ChatGPT / GPT Image / DALL·E / Sora)",
        "OpenAI",
        synthid=True,
        synthid_requires_watermark_action=True,
    ),
    _vendor(b"Google", "Google LLC", "Google (Gemini / Imagen)", "Google", synthid=True),
    _vendor(b"Stability AI", "Stability AI", "Stability AI (Stable Image / DreamStudio)", "Stability AI"),
    _vendor(b"Black Forest Labs", "Black Forest Labs", "Black Forest Labs (FLUX)", "Black Forest Labs"),
    _vendor(
        b"volcengine",
        "ByteDance (Volcano Engine)",
        "ByteDance Volcano Engine",
        "Volcano Engine",
    ),
    _vendor(
        "北京火山引擎科技有限公司",
        "ByteDance (Volcano Engine)",
        "ByteDance Volcano Engine",
        "Volcano Engine",
    ),
    _vendor(b"Byteplus", "BytePlus (ByteDance)", "BytePlus (ByteDance)", "BytePlus"),
    _vendor(
        b"Dreamina",
        "ByteDance (Dreamina)",
        "ByteDance Dreamina",
        "Dreamina",
        asserts_ai=True,
    ),
    # Amazon Bedrock signs Nova Canvas images and Nova Reel video as "Amazon Web
    # Services, Inc." with claim generator "Amazon Bedrock" (aws-samples outputs,
    # checked 2026-09-26). Listed before Canva: the Nova Canvas software agent
    # contains the Canva token, so a byte scan finds both.
    _vendor(b"Amazon Web Services", "Amazon", "Amazon Bedrock (Nova)", "Amazon"),
    _vendor(b"Canva", "Canva", "Canva (Magic Media)", "Canva"),
    _vendor(b"Eleven Labs", "ElevenLabs", "ElevenLabs", "ElevenLabs"),
    # fal signs as "fal - Features & Labels Inc." (common name "fal.ai"); "fal-ai" is
    # its claim-generator and software-agent prefix, which only the byte fallback reads.
    _vendor(b"Features & Labels", "fal.ai", "fal", "fal.ai", asserts_ai=True),
    _vendor(b"fal-ai", "fal.ai", "fal", "fal.ai", asserts_ai=True),
    _vendor(b"Bria", "Bria Artificial Intelligence", "Bria AI", "Bria", asserts_ai=True),
    # Ideogram signs its downloads' Content Credentials with "Ideogram, Inc"; the
    # issuer token is the org prefix (same substring-match class as "Bria" in
    # "Bria Artificial Intelligence"). Found as an unmapped signer on 4 corpus
    # uploads 2026-08-08 that identify reported as unknown-signer C2PA.
    _vendor(b"Ideogram", "Ideogram", "Ideogram", "Ideogram", asserts_ai=True),
    _vendor(b"xAI Grok Imagine", "xAI Grok Imagine", "xAI Grok Imagine", "xAI", asserts_ai=True),
    # The signer keeps its original name; the product is now Google Flow Music.
    _vendor(b"Producer.ai", "Producer.ai", GOOGLE_FLOW_MUSIC_PLATFORM, "Producer.ai", asserts_ai=True),
    _vendor(b"Synchronicity Labs", "Sync Labs", "sync. labs", "Sync Labs", asserts_ai=True),
    _vendor(b"PixVerse", "PixVerse", "PixVerse", "PixVerse", asserts_ai=True),
    _vendor(b"Suno Inc", "Suno", "Suno", "Suno", asserts_ai=True),
    _vendor(b"Udio", "Udio", "Udio", "Udio", asserts_ai=True),
    _vendor(b"Mirelo", "Mirelo AI", "Mirelo", "Mirelo", asserts_ai=True),
    _vendor(b"Inworld", "Inworld AI", "Inworld AI", "Inworld AI", asserts_ai=True),
    _vendor(b"pixelbin.io", "PixelBin.io", "Pixelbin", "PixelBin.io"),
    # This signature names only SPRING's legal entity, not a product. Preserve
    # that signer identity without guessing which product produced a file.
    _vendor(b"SPRING (SG) PTE. LTD.", "SPRING (SG) PTE. LTD.", "SPRING (SG) PTE. LTD.", "SPRING"),
    # These companies also sign ordinary edits and publications. Register the
    # signer identity for provenance display, but provide no AI platform and do
    # not let the identity assert an AI verdict.
    _vendor(
        b"TikTok Inc.",
        "TikTok",
        None,
        None,
        signer_platform="TikTok (C2PA signer)",
    ),
    _vendor(
        b"Bytedance Pte",
        "ByteDance",
        None,
        None,
        signer_platform="ByteDance (C2PA signer)",
        raw_signer_platforms=(
            (b"Bytedance Pte. Ltd.", "ByteDance (C2PA signer)"),
            (b"CapCut/", "CapCut (C2PA signer)"),
            (b"capcut c2pa-rs", "CapCut (C2PA signer)"),
        ),
    ),
    _vendor(
        b"Anthropic Claude Content Signing",
        "Anthropic Claude",
        None,
        None,
        signer_platform="Anthropic Claude (C2PA signer)",
    ),
    _vendor(
        b"Samsung Galaxy",
        "Samsung Galaxy",
        None,
        None,
        signer_platform="Samsung Galaxy (C2PA)",
    ),
    _vendor(
        b"com.asus.gallery",
        "ASUS Gallery",
        None,
        None,
        signer_platform="ASUS Gallery (C2PA signer)",
    ),
    # Certificate common name on Google Photos edits (Android and iOS). The
    # manifest also names Google LLC, so an AI edit establishes Google SynthID
    # (see ``SYNTHID_EDIT_SIGNERS``) and its platform label lives in ``identify``; an edited
    # Gemini or OpenAI generation keeps its generator.
    _vendor(b"Google Photos", "Google Photos", None, None),
    # Runway signs only its own models (Gen-4 image, Gen-4.5 video, measured
    # 2026-09-24: issuer "RUNWAY AI, INC.", software agent "Runway Image/Video
    # Generation"); a third-party model run inside Runway keeps its vendor's own
    # manifest (a Nano Banana 2 image came back with Google's). The C2PA
    # conformance list spells the organization "Runway AI, Inc".
    _vendor(b"RUNWAY AI, INC.", "Runway", "Runway", "Runway"),
    _vendor(b"Runway AI, Inc", "Runway", "Runway", "Runway"),
    _vendor(b"Pruna AI", "Pruna AI", "Pruna AI", "Pruna AI", asserts_ai=True),
    _vendor(b"Kling AI", "Kuaishou (Kling AI)", "Kuaishou Kling AI", "Kling AI", asserts_ai=True),
    # Topaz Labs, CyberLink PhotoDirector, Autoenhance.ai, vivo Albums, and Pixelcut
    # sign both AI-enhanced exports (recording compositeWithTrainedAlgorithmicMedia /
    # trainedAlgorithmicMedia) and non-AI edits or camera captures, so signer identity
    # alone never asserts AI origin (asserts_ai=False, matching Adobe and Canva).
    _vendor(b"Topaz Labs", "Topaz Labs", "Topaz Labs", "Topaz"),
    _vendor(b"CyberLink", "CyberLink PhotoDirector", "CyberLink PhotoDirector", "CyberLink"),
    _vendor(b"PhotoDirector", "CyberLink PhotoDirector", "CyberLink PhotoDirector", "PhotoDirector"),
    _vendor(b"AUTOENHANCE.AI", "Autoenhance.ai", "Autoenhance.ai", "Autoenhance.ai"),
    _vendor(b"vivo Mobile Communication", "vivo", "vivo", "vivo"),
    _vendor(b"Pixelcut", "Pixelcut", "Pixelcut", "Pixelcut"),
    _vendor(b"Meta Platforms", "Meta Platforms", "Meta AI", "Meta Platforms"),
    _vendor(b"Meta Media Foundation", "Meta Media Foundation", "Meta AI", "Meta Media Foundation"),
    # Services that re-sign other vendors' model output (signer organizations as
    # spelled; Lumo's certificate reads "Lumo Image Service"). Each declares its AI
    # step through the digital source type, so the identity asserts nothing. Kept
    # last among the named platforms; docs/module-internals.md explains why.
    _vendor(b"Picsart", "Picsart", "Picsart", "Picsart", generator_names_platform=False),
    _vendor(b"Magnific", "Magnific", "Magnific", "Magnific", generator_names_platform=False),
    _vendor(b"Perfect Corp", "Perfect Corp.", "Perfect Corp.", "Perfect Corp.", generator_names_platform=False),
    _vendor(b"Lumo", "Lumo", "Lumo", "Lumo", generator_names_platform=False),
    # ScaleUp's Nova app (ScaleUp Yazilim Hizmetleri certificate), an app over an
    # unnamed model. Its claim generator "Nova" would also name Amazon Nova, so only
    # the signer names the platform.
    _vendor(b"ScaleUp", "ScaleUp", "Nova (ScaleUp)", "ScaleUp", generator_names_platform=False),
    # Runware API signs generated media under "Runware Ltd" (common_name "Runware")
    # over multiple underlying models; kept with the re-signing services so a
    # generating vendor in the chain still wins.
    _vendor(b"Runware", "Runware", "Runware", "Runware", generator_names_platform=False),
    # Leonardo.Ai signs generated media under "Leonardo.Ai" (claim generator "Leonardo").
    _vendor(b"Leonardo.Ai", "Leonardo.Ai", "Leonardo.Ai", "Leonardo.Ai", generator_names_platform=False),
    # Prequel signs AI-enhanced edits under "Prequel Inc" (claim generator "Prequel").
    _vendor(b"Prequel Inc", "Prequel Inc", "Prequel", "Prequel", generator_names_platform=False),
    _vendor(b"Truepic", "Truepic", None, None),
)

C2PA_ISSUERS = {vendor.issuer: vendor.org for vendor in C2PA_AI_VENDORS}
# Google signers that re-encode media rather than generate it, so their Google
# LLC identity alone says nothing about SynthID. YouTube re-signs every upload
# with "YouTube Video Processing Services" (opened and transcoded, measured
# 2026-09-24): an xAI Grok video came back reading as Google SynthID. A manifest
# from one of these signers establishes SynthID only when the chain records a
# SynthID action, as a Gemini ingredient does. Google Photos is deliberately
# absent: its manifests record no SynthID action, yet Google's checker found
# SynthID on all four Photos AI edits tested (Ask, eraser and two other edits,
# 2026-09-25), although Google documents the mark only for Reimagine.
# Two small edits were oracle-indeterminate on 2026-10-01 UTC; Photos inference
# therefore carries a file-specific confirmation caveat in the report.
SYNTHID_EDIT_SIGNERS: tuple[bytes, ...] = (b"YouTube",)
C2PA_IDENTITY_AI_ORGS = frozenset(vendor.org for vendor in C2PA_AI_VENDORS if vendor.asserts_ai)
C2PA_SIGNER_PLATFORM_BY_ORG = {
    vendor.org: vendor.signer_platform for vendor in C2PA_AI_VENDORS if vendor.signer_platform is not None
}
C2PA_SIGNER_PLATFORMS = tuple(
    pair
    for vendor in C2PA_AI_VENDORS
    if vendor.signer_platform is not None
    for pair in (vendor.raw_signer_platforms or ((vendor.issuer, vendor.signer_platform),))
)

# Product-specific claim generators can sign through a different upstream issuer.
# Keep this attribution beside the issuer registry so every C2PA consumer has one
# canonical source rather than maintaining a derived product map in identify.py.
C2PA_CLAIM_GENERATOR_PLATFORMS: tuple[tuple[str, str], ...] = (
    ("grok imagine", "xAI Grok Imagine"),
    ("suno", "Suno"),
    ("adobe_firefly", "Adobe Firefly"),
    ("firefly", "Adobe Firefly"),
    ("dreamina", "ByteDance Dreamina"),
    ("pippit", "ByteDance Pippit"),
    ("dola", "ByteDance Dola"),
    ("sync labs", "sync. labs"),
    ("pixelbin.io", "Pixelbin"),
    ("higgsfield intone", "Higgsfield AI"),
    ("higgsfield ai", "Higgsfield AI"),
    ("intone", "Higgsfield AI"),
    ("genjutsu", "Higgsfield AI"),
    ("producer_ai", GOOGLE_FLOW_MUSIC_PLATFORM),
    ("mirelo", "Mirelo"),
    ("inworld ai", "Inworld AI"),
    ("inworld", "Inworld AI"),
    ("meta_ai", "Meta AI"),
    ("meta ai", "Meta AI"),
    ("seed audio", "ByteDance Seed Audio"),
    ("seed-tts", "ByteDance Seed Audio"),
    ("vibevoice", "Microsoft VibeVoice"),
    ("vibe voice", "Microsoft VibeVoice"),
    ("cosyvoice", "Alibaba Qwen"),
    ("cozyvoice", "Alibaba Qwen"),
    ("qwen audio", "Alibaba Qwen"),
    ("qwen-tts", "Alibaba Qwen"),
    ("nova sonic", "Amazon Bedrock (Nova)"),
    ("sonilo", "Sonilo"),
    ("flux.3", "Black Forest Labs (FLUX)"),
    ("flux 3", "Black Forest Labs (FLUX)"),
    ("flux.2", "Black Forest Labs (FLUX)"),
    ("flux.1", "Black Forest Labs (FLUX)"),
    ("happy horse", "Alibaba Tongyi (Wan, HappyHorse)"),
    ("happyhorse", "Alibaba Tongyi (Wan, HappyHorse)"),
    ("recraft.ai", "Recraft"),
    ("topaz labs image api", "Topaz Labs"),
    ("tiktok ad creative toolbox", "TikTok Ad Creative Toolbox"),
    ("fastvid", "FastVid"),
    ("ks-c2pa-service", "Kuaishou Kling AI"),
    ("pruna ai", "Pruna AI"),
    ("capcut", "CapCut (C2PA signer)"),
)
C2PA_NON_AI_SIGNER_LABELS: frozenset[str] = frozenset(
    {*(label for _, label in C2PA_SIGNER_PLATFORMS), "CapCut (C2PA signer)"}
)

C2PA_AI_TOOLS = {
    token.encode(): label
    for token, label in (
        ("GPT-4o", "GPT-4o"),
        ("ChatGPT", "ChatGPT"),
        ("Sora", "Sora"),
        ("DALL-E", "DALL·E"),
        ("DALL", "DALL·E"),
        ("Imagen", "Imagen"),
        ("Firefly", "Firefly"),
        ("Dreamina", "Dreamina"),
        ("Pippit", "Pippit"),
        ("Dola", "Dola"),
        ("FLUX.3", "FLUX.3"),
        ("FLUX 3", "FLUX.3"),
        ("FLUX.2", "FLUX.2"),
        ("FLUX.1", "FLUX.1"),
        ("Intone", "Higgsfield Intone"),
        ("Genjutsu", "Higgsfield Genjutsu"),
        ("HappyHorse", "HappyHorse"),
        ("Happy Horse", "HappyHorse"),
        ("Seed Audio", "Seed Audio"),
        ("VibeVoice", "VibeVoice"),
        ("CosyVoice", "CosyVoice"),
        ("Nova Sonic", "Nova Sonic"),
        ("Inworld", "Inworld TTS"),
        ("Mirelo", "Mirelo SFX"),
        ("TIKTOK AD Creative Toolbox", "TikTok Ad Creative Toolbox"),
    )
}


@dataclass(frozen=True, slots=True)
class C2paSoftBindingAlgorithm:
    """One normalized entry from the official C2PA soft-binding registry."""

    identifier: int
    algorithm: str
    kind: str
    decoded_media_types: tuple[str, ...]
    encoded_media_types: tuple[str, ...]
    display_label: str
    date_entered: str
    resolution_apis: tuple[str, ...]
    deprecated: bool


# These compact historical labels are the public display contract. The generated
# snapshot supplies every exact registered algorithm and its official-description
# fallback, while these prefixes keep existing output concise and stable.
_C2PA_SOFT_BINDING_LABEL_OVERRIDES = {
    b"com.adobe.trustmark": "Adobe TrustMark",
    b"com.adobe.icn": "Adobe Image Comparator Network",
    b"com.digimarc": "Digimarc Validate",
    b"com.imatag.lamark": "Imatag (Lamark)",
    b"ai.steg": "Steg.AI",
    b"com.microsoft.invismark": "Microsoft InvisMark",
    b"com.microsoft.wavmark": "Microsoft WavMark",
    b"com.verimatrix": "Verimatrix",
    b"com.nagra.nexguard": "NAGRA NexGuard",
    b"com.aiwatermark.pixelseal": "AIWatermark PixelSeal",
    b"com.aiwatermark.videoseal": "AIWatermark VideoSeal",
    b"com.aiwatermark.audioseal": "AIWatermark AudioSeal",
    b"no.incremental.jeevo.videoseal": "Jeevo VideoSeal",
    b"no.incremental.jeevo.audioseal": "Jeevo AudioSeal",
    b"ai.trufo": "Trufo PawPrint",
    b"app.overlai": "Overlai",
    b"com.markany": "MarkAny",
    b"com.mentaport": "Mentaport",
    b"es.lumatrace": "LumaTrace",
    b"ai.verda": "VerdaAI",
    b"ai.contentlens": "ContentLens",
    b"io.iscc": "ISCC (content code)",
}

C2PA_VENDOR_SOFT_BINDING_PREFIXES: tuple[C2paSoftBindingAlgorithm, ...] = (
    C2paSoftBindingAlgorithm(
        identifier=0,
        algorithm="com.suno.fingerprint",
        kind="fingerprint",
        decoded_media_types=("audio/*",),
        encoded_media_types=("audio/*",),
        display_label="Suno Audio Fingerprint",
        date_entered="",
        resolution_apis=(),
        deprecated=False,
    ),
)

C2PA_SOFT_BINDING_REGISTRY = tuple(C2paSoftBindingAlgorithm(*row) for row in C2PA_SOFT_BINDING_ROWS)


def _c2pa_soft_binding_label(entry: C2paSoftBindingAlgorithm) -> str:
    encoded_algorithm = entry.algorithm.encode()
    return next(
        (label for prefix, label in _C2PA_SOFT_BINDING_LABEL_OVERRIDES.items() if encoded_algorithm.startswith(prefix)),
        entry.display_label,
    )


C2PA_SOFT_BINDINGS = {entry.algorithm.encode(): _c2pa_soft_binding_label(entry) for entry in C2PA_SOFT_BINDING_REGISTRY}

AI_GENERATOR_TOKENS = frozenset(
    {
        "firefly",
        "dall-e",
        "dalle",
        "midjourney",
        "stable diffusion",
        "stable-diffusion",
        "stablediffusion",
        "comfyui",
        "automatic1111",
        "invokeai",
        "imagen",
        "gpt-image",
        "gpt image",
        "nano banana",
        "nightcafe",
        "ideogram",
        "leonardo",
        "flux",
        "dreamstudio",
        "novelai",
        "reve.com",
        # Luma AI stamps PNG tEXt Source="Luma AI" / Comment="Generated by
        # Luma AI's Uni-1 model (https://lumalabs.ai)"; the space-bearing token
        # avoids matching incidental "luma" runs (luma/chroma key names etc.).
        "luma ai",
        "lumalabs",
        "aphrodite ai",
        "apple photos clean up",
        "apple photos generative edit",
        "apple image playground",
        "fal-ai",
    }
)

_C2PA_ACTION_NAMES = _tokens("created|converted|edited|filtered|cropped|resized|opened|placed|watermarked.unbound")
C2PA_ACTIONS = {f"c2pa.{action}".encode(): action for action in _C2PA_ACTION_NAMES}
