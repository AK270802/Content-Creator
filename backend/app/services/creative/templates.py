"""
Editing templates.

A template is a structured configuration, not a label: the analysis scorer,
planner, validator, beat sync, music ranking, render engine and thumbnail
designer all read these fields directly. Adding a template means adding a
`_t(...)` entry here — the engine needs no changes.

Creator-inspired templates describe a *genre* of editing. They use original
styling only: no creator names, logos, fonts, sounds or assets are copied.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict, replace
from typing import Literal

TEMPLATE_SCHEMA_VERSION = 1

Category = Literal["creator", "music", "professional"]
DialoguePolicy = Literal["preserve", "trim_pauses", "music_first"]
HookStrategy = Literal[
    "strongest_statement", "biggest_action", "reveal_tease", "question",
    "scenic_establish", "emotional_peak", "result_first",
]
EndingStrategy = Literal["cta", "loop", "payoff", "fade_out", "callback", "title_card"]

# Transition names map 1:1 to ffmpeg xfade transitions, plus "cut".
SUPPORTED_TRANSITIONS = {
    "cut", "fade", "fadeblack", "fadewhite", "dissolve", "wipeleft", "wiperight",
    "slideleft", "slideright", "smoothleft", "smoothright", "circleopen",
    "zoomin", "radial", "hblur",
}
SUPPORTED_GRADES = {
    "natural", "clean_bright", "punchy", "vivid_pop", "teal_orange", "moody_dark",
    "warm_film", "luxury_gold", "cool_tech", "soft_pastel", "desat_doc", "high_contrast",
}
SUPPORTED_CAPTION_STYLES = {
    "none", "clean_minimal", "bold_pop", "karaoke_highlight", "meme_impact",
    "documentary_lower", "cinematic_title", "elegant_serif",
}
SUPPORTED_SFX = {"whoosh", "impact", "riser", "drop", "pop", "click", "ambience", "boom", "swell"}


@dataclass(frozen=True)
class Pacing:
    shot_min: float                 # shortest acceptable shot (s)
    shot_max: float                 # longest shot before a visual reset (s)
    cuts_per_minute: float          # target cut density
    rhythm: Literal["steady", "varied", "accelerating", "breathing"] = "varied"
    hook_max_seconds: float = 3.0


@dataclass(frozen=True)
class Selection:
    """Weights used by the analysis scorer when ranking shots (sum need not be 1)."""
    speech: float = 0.3
    motion: float = 0.2
    faces: float = 0.2
    quality: float = 0.2
    emotion: float = 0.1
    novelty: float = 0.1


@dataclass(frozen=True)
class TransitionPolicy:
    allowed: tuple[str, ...] = ("cut",)
    default: str = "cut"
    intensity: float = 0.2          # 0 = cuts only, 1 = transition on most boundaries
    duration: float = 0.35
    max_per_minute: float = 4.0


@dataclass(frozen=True)
class MotionPolicy:
    punch_in: Literal["none", "subtle", "dynamic"] = "subtle"
    punch_scale: float = 1.08       # zoom factor for a punch-in
    animated_zoom: bool = False     # slow push-in over the shot
    speed_ramps: bool = False
    slow_motion: bool = False       # only applied when source fps >= 48
    max_speed: float = 1.0          # speed-up for filler/transit shots


@dataclass(frozen=True)
class Typography:
    caption_style: str = "clean_minimal"
    caption_position: Literal["bottom", "center", "lower_third"] = "bottom"
    emphasis_words: bool = True
    uppercase: bool = False
    max_words_per_caption: int = 6
    title_card: bool = False
    section_labels: bool = False
    lower_thirds: bool = False
    progress_bar: bool = False


@dataclass(frozen=True)
class MusicPolicy:
    genres: tuple[str, ...] = ("chill_electronic",)
    moods: tuple[str, ...] = ("uplifting",)
    energy: float = 0.5             # 0-1
    bpm_range: tuple[int, int] = (90, 120)
    vocals_allowed: bool = False
    bed_db_under_speech: float = -22.0  # music level while someone talks
    bed_db_no_speech: float = -10.0     # music level with no dialogue
    beat_sync: float = 0.5          # 0 = ignore beats, 1 = snap every cut it safely can
    use_music: bool = True


@dataclass(frozen=True)
class SfxPolicy:
    level: Literal["none", "minimal", "moderate", "punchy"] = "minimal"
    kinds: tuple[str, ...] = ("whoosh",)
    max_per_minute: float = 3.0
    gain_db: float = -14.0


@dataclass(frozen=True)
class ThumbnailPolicy:
    concepts: tuple[str, ...] = ("bold_creator", "clean_editorial", "cinematic")
    headline_case: Literal["upper", "title"] = "upper"
    max_headline_words: int = 4
    accent: str = "#FFD400"


@dataclass(frozen=True)
class Template:
    id: str
    name: str
    category: Category
    description: str
    creative_direction: str
    platforms: tuple[str, ...]
    default_aspect: str
    aspect_ratios: tuple[str, ...]
    target_duration: float
    duration_range: tuple[float, float]
    hook: HookStrategy
    ending: EndingStrategy
    dialogue_policy: DialoguePolicy
    grade: str
    pacing: Pacing
    selection: Selection = field(default_factory=Selection)
    transitions: TransitionPolicy = field(default_factory=TransitionPolicy)
    motion: MotionPolicy = field(default_factory=MotionPolicy)
    typography: Typography = field(default_factory=Typography)
    music: MusicPolicy = field(default_factory=MusicPolicy)
    sfx: SfxPolicy = field(default_factory=SfxPolicy)
    thumbnail: ThumbnailPolicy = field(default_factory=ThumbnailPolicy)
    intensity: float = 0.5
    preview_palette: tuple[str, str] = ("#7c3aed", "#38bdf8")
    adaptation_rules: tuple[str, ...] = ()
    # Manual edits: ranges may cross shots and are only nudged off words
    free_ranges: bool = False
    # Render finishing: letterbox aspect (0 = none, landscape output only),
    # keep the location sound (engine, waves) up in the mix, camera shake on impacts
    letterbox: float = 0.0
    ambient_audio: bool = False
    impact_shake: bool = False
    # Creator beat-edit vocabulary: "letterbox_portrait" puts a landscape picture
    # whole on a black 9:16 frame; collage_strips > 0 turns drops into a
    # vertical-strip collage; bursts adds 2-4-frame burst sections; a set
    # source_audio_db overrides the camera-audio level (music-only edits).
    framing: str = "auto"
    collage_strips: int = 0
    bursts: bool = False
    source_audio_db: float | None = None
    schema_version: int = TEMPLATE_SCHEMA_VERSION

    def to_dict(self) -> dict:
        d = asdict(self)
        # tuples → lists for JSON
        return _listify(d)


def _listify(v):
    if isinstance(v, dict):
        return {k: _listify(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_listify(x) for x in v]
    return v


_SPEECH_SAFE = "Never cut inside a sentence; music and effects step back while someone speaks."
_NO_FAKE_BROLL = "If no supporting footage exists, use punch-ins and typography instead of inventing B-roll."
_ACTION_FIRST = "On dialogue-heavy footage, fall back to sentence-safe cuts and keep the strongest lines."
_LIMITED = "With little usable footage, extend shots and lean on typography rather than repeating clips."

TEMPLATES: dict[str, Template] = {}


def _t(**kw) -> None:
    t = Template(**kw)
    TEMPLATES[t.id] = t


# ── Creator and social-media editing ─────────────────────────────────────────

_t(
    id="viral_talking_head", name="Viral Talking-Head Hook", category="creator",
    description="Opens on the strongest line, tight pause removal, punch-ins on key points, bold captions with emphasis words.",
    creative_direction="A confident direct-to-camera piece: every second earns its place, emphasis lands on the words that matter.",
    platforms=("tiktok", "youtube_shorts", "instagram_reels"), default_aspect="9:16", aspect_ratios=("9:16", "1:1", "16:9"),
    target_duration=45, duration_range=(20, 90), hook="strongest_statement", ending="cta",
    dialogue_policy="trim_pauses", grade="clean_bright",
    pacing=Pacing(shot_min=1.2, shot_max=5.0, cuts_per_minute=22, rhythm="varied", hook_max_seconds=2.5),
    selection=Selection(speech=0.6, motion=0.05, faces=0.25, quality=0.15, emotion=0.2, novelty=0.05),
    transitions=TransitionPolicy(allowed=("cut",), default="cut", intensity=0.0, max_per_minute=0),
    motion=MotionPolicy(punch_in="dynamic", punch_scale=1.15),
    typography=Typography(caption_style="bold_pop", caption_position="center", uppercase=True, max_words_per_caption=3),
    music=MusicPolicy(genres=("minimal_tech", "lofi_hiphop"), moods=("confident", "focused"), energy=0.4, bpm_range=(85, 110), bed_db_under_speech=-26, beat_sync=0.2),
    sfx=SfxPolicy(level="minimal", kinds=("pop", "whoosh"), max_per_minute=3, gain_db=-18),
    thumbnail=ThumbnailPolicy(concepts=("bold_creator", "clean_editorial", "cinematic"), accent="#FFE14D"),
    preview_palette=("#111827", "#FFE14D"), adaptation_rules=(_SPEECH_SAFE, _NO_FAKE_BROLL),
)
_t(
    id="high_energy_challenge", name="High-Energy Challenge", category="creator",
    description="Big-stakes storytelling: cold open on the climax, fast escalation, countdown labels, punchy reveals and impact sounds. Original styling.",
    creative_direction="Make the stakes obvious in the first second, escalate relentlessly, and save a clear payoff for the end.",
    platforms=("youtube", "youtube_shorts"), default_aspect="16:9", aspect_ratios=("16:9", "9:16"),
    target_duration=120, duration_range=(30, 600), hook="result_first", ending="payoff",
    dialogue_policy="trim_pauses", grade="vivid_pop",
    pacing=Pacing(shot_min=0.8, shot_max=3.5, cuts_per_minute=34, rhythm="accelerating", hook_max_seconds=3.0),
    selection=Selection(speech=0.35, motion=0.35, faces=0.25, quality=0.1, emotion=0.35, novelty=0.2),
    transitions=TransitionPolicy(allowed=("cut", "zoomin", "fadewhite", "slideleft"), default="cut", intensity=0.35, duration=0.25, max_per_minute=8),
    motion=MotionPolicy(punch_in="dynamic", punch_scale=1.18, speed_ramps=True, max_speed=1.6),
    typography=Typography(caption_style="meme_impact", caption_position="center", uppercase=True, max_words_per_caption=3, section_labels=True, progress_bar=True),
    music=MusicPolicy(genres=("gaming_electronic", "edm", "trap"), moods=("energetic", "playful"), energy=0.85, bpm_range=(120, 150), bed_db_under_speech=-20, beat_sync=0.6),
    sfx=SfxPolicy(level="punchy", kinds=("whoosh", "impact", "riser", "pop", "boom"), max_per_minute=10, gain_db=-12),
    thumbnail=ThumbnailPolicy(concepts=("bold_creator", "cinematic", "clean_editorial"), accent="#FF3B30"),
    intensity=0.8, preview_palette=("#FF3B30", "#FFD60A"), adaptation_rules=(_SPEECH_SAFE, "Escalation needs progress; with one location, use section labels to mark stages."),
    impact_shake=True,
)
_t(
    id="business_clips", name="Business Insight Clips", category="creator",
    description="Direct hooks, bold readable captions, strategic zooms on the point being made, no fluff. Original styling.",
    creative_direction="Deliver one sharp business idea per clip: hook with the claim, prove it, land the takeaway.",
    platforms=("tiktok", "instagram_reels", "youtube_shorts", "linkedin"), default_aspect="9:16", aspect_ratios=("9:16", "1:1", "4:5"),
    target_duration=40, duration_range=(15, 75), hook="strongest_statement", ending="cta",
    dialogue_policy="trim_pauses", grade="high_contrast",
    pacing=Pacing(shot_min=1.5, shot_max=6.0, cuts_per_minute=18, rhythm="steady", hook_max_seconds=2.5),
    selection=Selection(speech=0.7, motion=0.0, faces=0.2, quality=0.1, emotion=0.15, novelty=0.05),
    transitions=TransitionPolicy(allowed=("cut",), default="cut", intensity=0.0, max_per_minute=0),
    motion=MotionPolicy(punch_in="dynamic", punch_scale=1.2),
    typography=Typography(caption_style="karaoke_highlight", caption_position="center", uppercase=True, max_words_per_caption=4, emphasis_words=True),
    music=MusicPolicy(genres=("minimal_tech", "corporate"), moods=("confident",), energy=0.35, bpm_range=(90, 115), bed_db_under_speech=-28, beat_sync=0.1),
    sfx=SfxPolicy(level="minimal", kinds=("click", "pop"), max_per_minute=2, gain_db=-20),
    thumbnail=ThumbnailPolicy(concepts=("clean_editorial", "bold_creator", "cinematic"), accent="#22C55E"),
    preview_palette=("#0B0B0B", "#22C55E"), adaptation_rules=(_SPEECH_SAFE, _NO_FAKE_BROLL),
)
_t(
    id="podcast_viral_clips", name="Podcast Viral Clips", category="creator",
    description="Dialogue-led opening, word-synced captions, speaker-framed punch-ins, almost no music under talk.",
    creative_direction="Find the exchange people will quote; keep the natural back-and-forth and let the words carry it.",
    platforms=("tiktok", "youtube_shorts", "instagram_reels"), default_aspect="9:16", aspect_ratios=("9:16", "1:1"),
    target_duration=55, duration_range=(20, 90), hook="strongest_statement", ending="loop",
    dialogue_policy="preserve", grade="natural",
    pacing=Pacing(shot_min=2.0, shot_max=8.0, cuts_per_minute=10, rhythm="breathing", hook_max_seconds=3.0),
    selection=Selection(speech=0.75, motion=0.0, faces=0.25, quality=0.05, emotion=0.3, novelty=0.0),
    transitions=TransitionPolicy(allowed=("cut",), default="cut", intensity=0.0, max_per_minute=0),
    motion=MotionPolicy(punch_in="subtle", punch_scale=1.1),
    typography=Typography(caption_style="karaoke_highlight", caption_position="lower_third", max_words_per_caption=4),
    music=MusicPolicy(genres=("lofi_hiphop", "ambient"), moods=("calm",), energy=0.25, bpm_range=(70, 95), bed_db_under_speech=-32, beat_sync=0.0),
    sfx=SfxPolicy(level="none", kinds=(), max_per_minute=0),
    thumbnail=ThumbnailPolicy(concepts=("bold_creator", "clean_editorial", "cinematic"), accent="#F97316"),
    preview_palette=("#1F2937", "#F97316"), adaptation_rules=(_SPEECH_SAFE, "Never reorder a question away from its answer."),
)
_t(
    id="faceless_documentary", name="Faceless Documentary Storytelling", category="creator",
    description="Narration over supporting footage, atmospheric bed, deliberate reveals, clean chapter titles.",
    creative_direction="A calm, curious narrator guides the viewer; visuals illustrate each claim and reveals are paced.",
    platforms=("youtube",), default_aspect="16:9", aspect_ratios=("16:9", "9:16"),
    target_duration=240, duration_range=(60, 900), hook="question", ending="callback",
    dialogue_policy="preserve", grade="desat_doc",
    pacing=Pacing(shot_min=2.5, shot_max=9.0, cuts_per_minute=9, rhythm="breathing", hook_max_seconds=5.0),
    selection=Selection(speech=0.45, motion=0.15, faces=0.0, quality=0.3, emotion=0.2, novelty=0.3),
    transitions=TransitionPolicy(allowed=("cut", "dissolve", "fadeblack"), default="dissolve", intensity=0.35, duration=0.8, max_per_minute=3),
    motion=MotionPolicy(punch_in="none", animated_zoom=True, punch_scale=1.06),
    typography=Typography(caption_style="documentary_lower", caption_position="bottom", title_card=True, section_labels=True),
    music=MusicPolicy(genres=("documentary", "ambient", "cinematic_orchestral"), moods=("mysterious", "reflective"), energy=0.3, bpm_range=(60, 95), bed_db_under_speech=-24, beat_sync=0.15),
    sfx=SfxPolicy(level="minimal", kinds=("swell", "ambience"), max_per_minute=2, gain_db=-18),
    thumbnail=ThumbnailPolicy(concepts=("cinematic", "clean_editorial", "bold_creator"), headline_case="title", accent="#E5C07B"),
    preview_palette=("#1C1917", "#E5C07B"), adaptation_rules=(_SPEECH_SAFE, _LIMITED),
)
_t(
    id="educational_explainer", name="Educational Explainer", category="creator",
    description="Clear sections, step labels, callouts on key terms, steady pacing that leaves time to understand.",
    creative_direction="Teach one thing well: state the outcome, break it into steps, recap at the end.",
    platforms=("youtube", "linkedin"), default_aspect="16:9", aspect_ratios=("16:9", "1:1", "9:16"),
    target_duration=180, duration_range=(45, 900), hook="result_first", ending="cta",
    dialogue_policy="preserve", grade="clean_bright",
    pacing=Pacing(shot_min=2.5, shot_max=10.0, cuts_per_minute=8, rhythm="steady", hook_max_seconds=4.0),
    selection=Selection(speech=0.6, motion=0.1, faces=0.1, quality=0.25, emotion=0.05, novelty=0.15),
    transitions=TransitionPolicy(allowed=("cut", "slideleft", "fade"), default="cut", intensity=0.2, duration=0.4, max_per_minute=2),
    motion=MotionPolicy(punch_in="subtle", punch_scale=1.08),
    typography=Typography(caption_style="clean_minimal", caption_position="bottom", section_labels=True, lower_thirds=True, progress_bar=True),
    music=MusicPolicy(genres=("corporate", "minimal_tech", "acoustic"), moods=("focused", "uplifting"), energy=0.3, bpm_range=(85, 110), bed_db_under_speech=-28, beat_sync=0.0),
    sfx=SfxPolicy(level="minimal", kinds=("click", "pop"), max_per_minute=2, gain_db=-20),
    thumbnail=ThumbnailPolicy(concepts=("clean_editorial", "bold_creator", "cinematic"), headline_case="title", accent="#3B82F6"),
    preview_palette=("#0F172A", "#3B82F6"), adaptation_rules=(_SPEECH_SAFE, "Keep steps in their original order."),
)
_t(
    id="motivational_speech", name="Motivational Speech", category="creator",
    description="Strong statements, meaningful pauses kept, swelling score, restrained cinematic accents.",
    creative_direction="Build from a quiet truth to a rousing conclusion; let the pauses breathe before the big lines.",
    platforms=("youtube_shorts", "instagram_reels", "tiktok"), default_aspect="9:16", aspect_ratios=("9:16", "16:9"),
    target_duration=60, duration_range=(30, 120), hook="strongest_statement", ending="payoff",
    dialogue_policy="preserve", grade="moody_dark",
    pacing=Pacing(shot_min=2.0, shot_max=7.0, cuts_per_minute=12, rhythm="accelerating", hook_max_seconds=3.0),
    selection=Selection(speech=0.55, motion=0.1, faces=0.15, quality=0.2, emotion=0.45, novelty=0.05),
    transitions=TransitionPolicy(allowed=("cut", "fadeblack", "dissolve"), default="cut", intensity=0.2, duration=0.6, max_per_minute=2),
    motion=MotionPolicy(punch_in="subtle", animated_zoom=True, punch_scale=1.1, slow_motion=True),
    typography=Typography(caption_style="cinematic_title", caption_position="center", uppercase=True, max_words_per_caption=4),
    music=MusicPolicy(genres=("cinematic_orchestral", "epic_trailer"), moods=("inspiring", "emotional"), energy=0.6, bpm_range=(70, 110), bed_db_under_speech=-20, beat_sync=0.3),
    sfx=SfxPolicy(level="minimal", kinds=("swell", "boom"), max_per_minute=2, gain_db=-16),
    thumbnail=ThumbnailPolicy(concepts=("cinematic", "bold_creator", "clean_editorial"), accent="#F59E0B"),
    preview_palette=("#0C0A09", "#F59E0B"), adaptation_rules=(_SPEECH_SAFE,),
)
_t(
    id="comedy_meme", name="Comedy & Meme Edit", category="creator",
    description="Timing-first cuts, reaction holds, punchline captions, well-placed sound gags and freeze-frame beats.",
    creative_direction="Set up, pause, punchline. Cut on the laugh, hold on the reaction, never step on the joke.",
    platforms=("tiktok", "instagram_reels", "youtube_shorts"), default_aspect="9:16", aspect_ratios=("9:16", "1:1"),
    target_duration=35, duration_range=(10, 75), hook="reveal_tease", ending="loop",
    dialogue_policy="trim_pauses", grade="vivid_pop",
    pacing=Pacing(shot_min=0.7, shot_max=4.0, cuts_per_minute=28, rhythm="varied", hook_max_seconds=2.0),
    selection=Selection(speech=0.4, motion=0.2, faces=0.35, quality=0.05, emotion=0.45, novelty=0.2),
    transitions=TransitionPolicy(allowed=("cut", "zoomin"), default="cut", intensity=0.15, duration=0.2, max_per_minute=4),
    motion=MotionPolicy(punch_in="dynamic", punch_scale=1.3, speed_ramps=True, max_speed=1.5),
    typography=Typography(caption_style="meme_impact", caption_position="center", uppercase=True, max_words_per_caption=4),
    music=MusicPolicy(genres=("funk", "pop_instrumental"), moods=("playful", "quirky"), energy=0.6, bpm_range=(95, 125), bed_db_under_speech=-26, beat_sync=0.3),
    sfx=SfxPolicy(level="punchy", kinds=("pop", "boom", "whoosh", "click"), max_per_minute=8, gain_db=-12),
    thumbnail=ThumbnailPolicy(concepts=("bold_creator", "clean_editorial", "cinematic"), accent="#A3E635"),
    intensity=0.7, preview_palette=("#18181B", "#A3E635"), adaptation_rules=(_SPEECH_SAFE, "Hold at least 0.6s on a reaction after a punchline."),
)
_t(
    id="gaming_montage", name="Gaming Montage", category="creator",
    description="Action highlights only, impacts on the hits, speed ramps into key plays, energetic electronic score.",
    creative_direction="Only the plays worth replaying: ramp into the moment, hit on the beat, cut before it drags.",
    platforms=("youtube", "tiktok", "youtube_shorts"), default_aspect="16:9", aspect_ratios=("16:9", "9:16"),
    target_duration=60, duration_range=(20, 240), hook="biggest_action", ending="payoff",
    dialogue_policy="music_first", grade="punchy",
    pacing=Pacing(shot_min=0.6, shot_max=3.0, cuts_per_minute=40, rhythm="accelerating", hook_max_seconds=2.0),
    selection=Selection(speech=0.05, motion=0.6, faces=0.0, quality=0.15, emotion=0.25, novelty=0.3),
    transitions=TransitionPolicy(allowed=("cut", "zoomin", "fadewhite", "hblur"), default="cut", intensity=0.3, duration=0.2, max_per_minute=10),
    motion=MotionPolicy(punch_in="dynamic", punch_scale=1.15, speed_ramps=True, slow_motion=True, max_speed=1.8),
    typography=Typography(caption_style="meme_impact", caption_position="center", uppercase=True, max_words_per_caption=2),
    music=MusicPolicy(genres=("gaming_electronic", "edm", "phonk"), moods=("energetic", "aggressive"), energy=0.9, bpm_range=(125, 160), bed_db_under_speech=-14, bed_db_no_speech=-6, beat_sync=0.9),
    sfx=SfxPolicy(level="punchy", kinds=("impact", "whoosh", "boom"), max_per_minute=12, gain_db=-12),
    thumbnail=ThumbnailPolicy(concepts=("bold_creator", "cinematic", "clean_editorial"), accent="#22D3EE"),
    intensity=0.85, preview_palette=("#020617", "#22D3EE"), adaptation_rules=(_ACTION_FIRST,),
    impact_shake=True,
    collage_strips=4,
)
_t(
    id="reaction_video", name="Reaction Video", category="creator",
    description="Reactions are sacred: dialogue first, dynamic framing on faces, emphasis only where the reaction peaks.",
    creative_direction="The audience watches the face: keep every genuine reaction and the line that caused it.",
    platforms=("youtube", "tiktok"), default_aspect="16:9", aspect_ratios=("16:9", "9:16"),
    target_duration=150, duration_range=(30, 900), hook="emotional_peak", ending="payoff",
    dialogue_policy="preserve", grade="natural",
    pacing=Pacing(shot_min=1.5, shot_max=8.0, cuts_per_minute=12, rhythm="varied", hook_max_seconds=3.0),
    selection=Selection(speech=0.45, motion=0.1, faces=0.45, quality=0.1, emotion=0.5, novelty=0.05),
    transitions=TransitionPolicy(allowed=("cut",), default="cut", intensity=0.0, max_per_minute=0),
    motion=MotionPolicy(punch_in="dynamic", punch_scale=1.2),
    typography=Typography(caption_style="bold_pop", caption_position="bottom", max_words_per_caption=4),
    music=MusicPolicy(genres=("lofi_hiphop", "pop_instrumental"), moods=("playful",), energy=0.35, bpm_range=(85, 110), bed_db_under_speech=-30, beat_sync=0.0),
    sfx=SfxPolicy(level="minimal", kinds=("pop", "boom"), max_per_minute=3, gain_db=-16),
    thumbnail=ThumbnailPolicy(concepts=("bold_creator", "clean_editorial", "cinematic"), accent="#F43F5E"),
    preview_palette=("#111827", "#F43F5E"), adaptation_rules=(_SPEECH_SAFE, "Never cut away during a reaction peak."),
)

# ── Music-driven and cinematic editing ───────────────────────────────────────

_t(
    id="phonk_velocity", name="Phonk Velocity Edit", category="music",
    description="Action-led pacing, cuts and ramps locked to bass hits, high-contrast grade when the footage takes it.",
    creative_direction="Momentum and attitude: every bass hit lands on motion, slow-mo only on the hero moment.",
    platforms=("tiktok", "instagram_reels", "youtube_shorts"), default_aspect="9:16", aspect_ratios=("9:16", "16:9"),
    target_duration=30, duration_range=(12, 60), hook="biggest_action", ending="loop",
    dialogue_policy="music_first", grade="high_contrast",
    pacing=Pacing(shot_min=0.4, shot_max=2.2, cuts_per_minute=55, rhythm="accelerating", hook_max_seconds=1.5),
    selection=Selection(speech=0.0, motion=0.65, faces=0.05, quality=0.2, emotion=0.2, novelty=0.3),
    transitions=TransitionPolicy(allowed=("cut", "zoomin", "fadewhite", "hblur"), default="cut", intensity=0.35, duration=0.15, max_per_minute=24),
    motion=MotionPolicy(punch_in="dynamic", punch_scale=1.2, speed_ramps=True, slow_motion=True, max_speed=2.0),
    typography=Typography(caption_style="none"),
    music=MusicPolicy(genres=("phonk", "trap"), moods=("aggressive", "dark"), energy=0.95, bpm_range=(120, 170), bed_db_no_speech=-5, beat_sync=1.0),
    sfx=SfxPolicy(level="moderate", kinds=("impact", "whoosh", "boom", "riser"), max_per_minute=26, gain_db=-14),
    thumbnail=ThumbnailPolicy(concepts=("cinematic", "bold_creator", "clean_editorial"), accent="#A855F7"),
    intensity=0.9, preview_palette=("#09090B", "#A855F7"), adaptation_rules=(_ACTION_FIRST, "Dialogue footage keeps its sentences; beat snapping only moves cuts at sentence gaps."),
    impact_shake=True,
    collage_strips=4,
)
_t(
    id="trap_hiphop_edit", name="Trap & Hip-Hop Music Edit", category="music",
    description="Rhythm-led cutting, beat-synced transitions and text, restrained typography and motion accents.",
    creative_direction="Edit like a music video: the beat sets the cut, the hook line gets the spotlight.",
    platforms=("instagram_reels", "tiktok", "youtube"), default_aspect="9:16", aspect_ratios=("9:16", "16:9"),
    target_duration=40, duration_range=(15, 90), hook="biggest_action", ending="loop",
    dialogue_policy="music_first", grade="punchy",
    pacing=Pacing(shot_min=0.5, shot_max=3.0, cuts_per_minute=42, rhythm="varied", hook_max_seconds=2.0),
    selection=Selection(speech=0.05, motion=0.5, faces=0.2, quality=0.25, emotion=0.2, novelty=0.3),
    transitions=TransitionPolicy(allowed=("cut", "slideleft", "slideright", "zoomin"), default="cut", intensity=0.3, duration=0.2, max_per_minute=10),
    motion=MotionPolicy(punch_in="dynamic", punch_scale=1.12, speed_ramps=True, max_speed=1.5),
    typography=Typography(caption_style="clean_minimal", caption_position="center", uppercase=True, max_words_per_caption=2),
    music=MusicPolicy(genres=("trap", "hiphop", "boom_bap"), moods=("confident", "dark"), energy=0.8, bpm_range=(70, 150), bed_db_no_speech=-6, beat_sync=0.95),
    sfx=SfxPolicy(level="minimal", kinds=("whoosh",), max_per_minute=4, gain_db=-16),
    thumbnail=ThumbnailPolicy(concepts=("cinematic", "bold_creator", "clean_editorial"), accent="#EAB308"),
    intensity=0.75, preview_palette=("#0A0A0A", "#EAB308"), adaptation_rules=(_ACTION_FIRST,),
    impact_shake=True,
    collage_strips=4,
)
_t(
    id="luxury_cinematic", name="Luxury Cinematic Edit", category="music",
    description="Elegant pacing, gold-tinted grade, slow push-ins, refined serif titles and atmospheric score.",
    creative_direction="Unhurried and premium: long graceful shots, every movement smooth, typography whisper-quiet.",
    platforms=("instagram_feed", "youtube", "instagram_reels"), default_aspect="16:9", aspect_ratios=("16:9", "4:5", "9:16"),
    target_duration=45, duration_range=(15, 120), hook="scenic_establish", ending="title_card",
    dialogue_policy="music_first", grade="luxury_gold",
    pacing=Pacing(shot_min=2.0, shot_max=6.0, cuts_per_minute=14, rhythm="breathing", hook_max_seconds=3.5),
    selection=Selection(speech=0.05, motion=0.2, faces=0.1, quality=0.55, emotion=0.2, novelty=0.25),
    transitions=TransitionPolicy(allowed=("cut", "dissolve", "fadeblack", "smoothleft"), default="dissolve", intensity=0.55, duration=0.9, max_per_minute=6),
    motion=MotionPolicy(punch_in="none", animated_zoom=True, punch_scale=1.06, slow_motion=True),
    typography=Typography(caption_style="elegant_serif", caption_position="lower_third", title_card=True),
    music=MusicPolicy(genres=("cinematic_orchestral", "ambient", "chill_electronic"), moods=("elegant", "dreamy"), energy=0.35, bpm_range=(60, 100), bed_db_no_speech=-9, beat_sync=0.5),
    sfx=SfxPolicy(level="minimal", kinds=("swell", "ambience"), max_per_minute=2, gain_db=-20),
    thumbnail=ThumbnailPolicy(concepts=("cinematic", "clean_editorial", "bold_creator"), headline_case="title", accent="#D4AF37"),
    intensity=0.4, preview_palette=("#0B0B0B", "#D4AF37"), adaptation_rules=(_LIMITED,),
    letterbox=2.39,
)
_t(
    id="dark_cinematic_trailer", name="Dark Cinematic Trailer", category="music",
    description="Tension build, sound-designed hits and silence, deliberate black-frame pauses, dramatic final reveal.",
    creative_direction="Withhold, build, release: short glimpses with growing intensity, then one decisive reveal.",
    platforms=("youtube", "instagram_reels"), default_aspect="16:9", aspect_ratios=("16:9", "9:16"),
    target_duration=60, duration_range=(20, 150), hook="reveal_tease", ending="title_card",
    dialogue_policy="trim_pauses", grade="moody_dark",
    pacing=Pacing(shot_min=0.8, shot_max=5.0, cuts_per_minute=24, rhythm="accelerating", hook_max_seconds=3.0),
    selection=Selection(speech=0.25, motion=0.35, faces=0.15, quality=0.25, emotion=0.45, novelty=0.3),
    transitions=TransitionPolicy(allowed=("cut", "fadeblack", "dissolve"), default="fadeblack", intensity=0.5, duration=0.5, max_per_minute=8),
    motion=MotionPolicy(punch_in="subtle", animated_zoom=True, punch_scale=1.08, slow_motion=True, speed_ramps=True, max_speed=1.3),
    typography=Typography(caption_style="cinematic_title", caption_position="center", uppercase=True, title_card=True, max_words_per_caption=3),
    music=MusicPolicy(genres=("epic_trailer", "cinematic_orchestral", "dark_ambient"), moods=("tense", "dark"), energy=0.7, bpm_range=(60, 130), bed_db_under_speech=-18, bed_db_no_speech=-6, beat_sync=0.7),
    sfx=SfxPolicy(level="moderate", kinds=("boom", "riser", "impact", "whoosh"), max_per_minute=8, gain_db=-12),
    thumbnail=ThumbnailPolicy(concepts=("cinematic", "bold_creator", "clean_editorial"), accent="#DC2626"),
    intensity=0.75, preview_palette=("#030712", "#DC2626"), adaptation_rules=(_SPEECH_SAFE,),
    letterbox=2.39,
)
_t(
    id="travel_cinematic", name="Travel Cinematic", category="music",
    description="Scenic establishing shots, location titles, rhythmic montage of details, ambient sound kept.",
    creative_direction="Take the viewer there: wide to detail, a sense of place, and a montage that moves with the music.",
    platforms=("youtube", "instagram_reels"), default_aspect="16:9", aspect_ratios=("16:9", "9:16", "4:5"),
    target_duration=75, duration_range=(20, 300), hook="scenic_establish", ending="fade_out",
    dialogue_policy="music_first", grade="teal_orange",
    pacing=Pacing(shot_min=1.0, shot_max=5.0, cuts_per_minute=26, rhythm="varied", hook_max_seconds=3.0),
    selection=Selection(speech=0.1, motion=0.35, faces=0.05, quality=0.45, emotion=0.15, novelty=0.45),
    transitions=TransitionPolicy(allowed=("cut", "smoothleft", "smoothright", "dissolve", "slideleft"), default="cut", intensity=0.35, duration=0.5, max_per_minute=8),
    motion=MotionPolicy(punch_in="none", animated_zoom=True, punch_scale=1.06, speed_ramps=True, slow_motion=True, max_speed=1.5),
    typography=Typography(caption_style="cinematic_title", caption_position="center", title_card=True, section_labels=True),
    music=MusicPolicy(genres=("chill_electronic", "acoustic", "cinematic_orchestral"), moods=("adventurous", "uplifting"), energy=0.6, bpm_range=(90, 125), bed_db_under_speech=-20, bed_db_no_speech=-8, beat_sync=0.8),
    sfx=SfxPolicy(level="minimal", kinds=("whoosh", "ambience"), max_per_minute=4, gain_db=-18),
    thumbnail=ThumbnailPolicy(concepts=("cinematic", "clean_editorial", "bold_creator"), headline_case="title", accent="#F59E0B"),
    preview_palette=("#0E7490", "#F59E0B"), adaptation_rules=(_LIMITED,),
    letterbox=2.2,
)
_t(
    id="lifestyle_vlog", name="Lifestyle & Daily Vlog", category="music",
    description="Natural pacing, cohesive warm grade, clean cuts, captions only where they help, music under talk.",
    creative_direction="Feels like spending a day together: honest moments, gentle rhythm, warm and cohesive.",
    platforms=("youtube", "instagram_reels"), default_aspect="16:9", aspect_ratios=("16:9", "9:16"),
    target_duration=180, duration_range=(30, 900), hook="emotional_peak", ending="cta",
    dialogue_policy="trim_pauses", grade="warm_film",
    pacing=Pacing(shot_min=1.5, shot_max=8.0, cuts_per_minute=14, rhythm="varied", hook_max_seconds=4.0),
    selection=Selection(speech=0.4, motion=0.15, faces=0.25, quality=0.2, emotion=0.3, novelty=0.2),
    transitions=TransitionPolicy(allowed=("cut", "dissolve", "slideleft"), default="cut", intensity=0.15, duration=0.4, max_per_minute=3),
    motion=MotionPolicy(punch_in="subtle", punch_scale=1.08),
    typography=Typography(caption_style="clean_minimal", caption_position="bottom", section_labels=True),
    music=MusicPolicy(genres=("acoustic", "lofi_hiphop", "pop_instrumental"), moods=("warm", "uplifting"), energy=0.45, bpm_range=(85, 115), bed_db_under_speech=-26, beat_sync=0.3),
    sfx=SfxPolicy(level="minimal", kinds=("whoosh", "pop"), max_per_minute=2, gain_db=-18),
    thumbnail=ThumbnailPolicy(concepts=("clean_editorial", "bold_creator", "cinematic"), headline_case="title", accent="#FB923C"),
    preview_palette=("#431407", "#FB923C"), adaptation_rules=(_SPEECH_SAFE,),
)
_t(
    id="fashion_beauty", name="Fashion & Beauty", category="music",
    description="Subject-focused framing, polished soft grade, detail shots on rhythm, elegant typography.",
    creative_direction="The look is the star: frame the subject, celebrate texture and detail, cut with the groove.",
    platforms=("instagram_reels", "tiktok", "instagram_portrait"), default_aspect="9:16", aspect_ratios=("9:16", "4:5"),
    target_duration=30, duration_range=(10, 75), hook="reveal_tease", ending="loop",
    dialogue_policy="music_first", grade="soft_pastel",
    pacing=Pacing(shot_min=0.8, shot_max=3.5, cuts_per_minute=32, rhythm="varied", hook_max_seconds=2.0),
    selection=Selection(speech=0.1, motion=0.3, faces=0.35, quality=0.45, emotion=0.15, novelty=0.3),
    transitions=TransitionPolicy(allowed=("cut", "smoothleft", "dissolve", "zoomin"), default="cut", intensity=0.3, duration=0.3, max_per_minute=8),
    motion=MotionPolicy(punch_in="subtle", animated_zoom=True, punch_scale=1.1, slow_motion=True),
    typography=Typography(caption_style="elegant_serif", caption_position="lower_third", max_words_per_caption=4),
    music=MusicPolicy(genres=("pop_instrumental", "chill_electronic", "synthwave"), moods=("stylish", "dreamy"), energy=0.6, bpm_range=(95, 128), bed_db_under_speech=-22, bed_db_no_speech=-7, beat_sync=0.85),
    sfx=SfxPolicy(level="minimal", kinds=("whoosh", "click"), max_per_minute=3, gain_db=-18),
    thumbnail=ThumbnailPolicy(concepts=("clean_editorial", "cinematic", "bold_creator"), headline_case="title", accent="#F472B6"),
    preview_palette=("#FDF2F8", "#DB2777"), adaptation_rules=(_SPEECH_SAFE,),
)
_t(
    id="fitness_transformation", name="Fitness & Gym Transformation", category="music",
    description="Cold open on the heaviest lift, prep vs action alternation, impacts on peak reps, earned payoff.",
    creative_direction="Show the struggle and the result: the hardest rep up front, effort building, payoff at the end.",
    platforms=("instagram_reels", "tiktok", "youtube_shorts"), default_aspect="9:16", aspect_ratios=("9:16", "16:9"),
    target_duration=40, duration_range=(15, 120), hook="biggest_action", ending="payoff",
    dialogue_policy="music_first", grade="high_contrast",
    pacing=Pacing(shot_min=0.6, shot_max=3.5, cuts_per_minute=34, rhythm="accelerating", hook_max_seconds=2.0),
    selection=Selection(speech=0.1, motion=0.55, faces=0.15, quality=0.2, emotion=0.35, novelty=0.2),
    transitions=TransitionPolicy(allowed=("cut", "zoomin", "fadewhite"), default="cut", intensity=0.2, duration=0.2, max_per_minute=6),
    motion=MotionPolicy(punch_in="dynamic", punch_scale=1.15, speed_ramps=True, slow_motion=True, max_speed=1.6),
    typography=Typography(caption_style="bold_pop", caption_position="center", uppercase=True, max_words_per_caption=3, section_labels=True),
    music=MusicPolicy(genres=("phonk", "trap", "edm", "hiphop"), moods=("aggressive", "motivational"), energy=0.85, bpm_range=(110, 150), bed_db_under_speech=-18, bed_db_no_speech=-6, beat_sync=0.85),
    sfx=SfxPolicy(level="moderate", kinds=("impact", "whoosh", "boom"), max_per_minute=6, gain_db=-14),
    thumbnail=ThumbnailPolicy(concepts=("bold_creator", "cinematic", "clean_editorial"), accent="#EF4444"),
    intensity=0.8, preview_palette=("#18181B", "#EF4444"), adaptation_rules=(_ACTION_FIRST, "Keep before/after in chronological order."),
    impact_shake=True,
)
_t(
    id="creator_amv_edit", name="Creator Beat Edit (AMV style)", category="music",
    description="Landscape picture letterboxed on a black 9:16 frame. A breathing intro, then calm/explode cycles: vertical-strip collages on the drops, 2-4-frame bursts with colour flashes and glitches, held close-ups between. Music only.",
    creative_direction="Calm, explode, calm, explode: every hit lands on the beat, collages build on the drops, faces hold between the storms.",
    platforms=("tiktok", "instagram_reels", "youtube_shorts"), default_aspect="9:16", aspect_ratios=("9:16",),
    target_duration=35, duration_range=(12, 60), hook="emotional_peak", ending="fade_out",
    dialogue_policy="music_first", grade="moody_dark",
    pacing=Pacing(shot_min=0.1, shot_max=3.0, cuts_per_minute=70, rhythm="breathing", hook_max_seconds=2.0),
    selection=Selection(speech=0.0, motion=0.45, faces=0.25, quality=0.3, emotion=0.3, novelty=0.3),
    transitions=TransitionPolicy(allowed=("cut",), default="cut", intensity=0.0, max_per_minute=0),
    motion=MotionPolicy(punch_in="dynamic", punch_scale=1.12, animated_zoom=True, max_speed=1.0),
    typography=Typography(caption_style="none"),
    music=MusicPolicy(genres=("phonk", "trap", "edm"), moods=("aggressive", "dark"), energy=0.9, bpm_range=(120, 160),
                      bed_db_under_speech=-6, bed_db_no_speech=-3, beat_sync=1.0),
    sfx=SfxPolicy(level="moderate", kinds=("impact", "riser", "whoosh"), max_per_minute=18, gain_db=-14),
    thumbnail=ThumbnailPolicy(concepts=("cinematic", "bold_creator", "clean_editorial"), accent="#E11D48"),
    intensity=0.95, preview_palette=("#0A0A0A", "#E11D48"),
    adaptation_rules=("Music only: camera audio is muted.", "With few shots, collage strips and bursts reuse different offsets of the same shots."),
    framing="letterbox_portrait", collage_strips=5, bursts=True, source_audio_db=-60.0,
)
_t(
    id="automotive_cinematic", name="Car & Automotive Cinematic", category="music",
    description="Vehicle-hero framing, motion-aware cuts, engine sound preserved and mixed with the score.",
    creative_direction="Let the machine perform: rolling shots, detail glints, and the engine as part of the soundtrack.",
    platforms=("youtube", "instagram_reels"), default_aspect="16:9", aspect_ratios=("16:9", "9:16"),
    target_duration=60, duration_range=(20, 180), hook="biggest_action", ending="title_card",
    dialogue_policy="music_first", grade="cool_tech",
    pacing=Pacing(shot_min=1.0, shot_max=4.5, cuts_per_minute=26, rhythm="accelerating", hook_max_seconds=2.5),
    selection=Selection(speech=0.05, motion=0.5, faces=0.0, quality=0.4, emotion=0.15, novelty=0.35),
    transitions=TransitionPolicy(allowed=("cut", "smoothleft", "smoothright", "hblur", "fadeblack"), default="cut", intensity=0.3, duration=0.3, max_per_minute=14),
    motion=MotionPolicy(punch_in="subtle", animated_zoom=True, punch_scale=1.08, speed_ramps=True, slow_motion=True, max_speed=1.4),
    typography=Typography(caption_style="cinematic_title", caption_position="lower_third", title_card=True),
    music=MusicPolicy(genres=("synthwave", "edm", "epic_trailer"), moods=("powerful", "sleek"), energy=0.75, bpm_range=(100, 140), bed_db_under_speech=-20, bed_db_no_speech=-11, beat_sync=0.75),
    sfx=SfxPolicy(level="moderate", kinds=("whoosh", "riser", "impact"), max_per_minute=12, gain_db=-15),
    thumbnail=ThumbnailPolicy(concepts=("cinematic", "bold_creator", "clean_editorial"), accent="#38BDF8"),
    preview_palette=("#0F172A", "#38BDF8"), adaptation_rules=("Keep the original engine audio at a higher level than typical ambience.",),
    letterbox=2.39, ambient_audio=True,
)
_t(
    id="tech_product_showcase", name="Tech Product Showcase", category="music",
    description="Hero product shots, feature callouts, close-up details, clean slides and a crisp cool grade.",
    creative_direction="Precise and premium: one feature per beat, each introduced with a clean label.",
    platforms=("youtube", "linkedin", "instagram_reels"), default_aspect="16:9", aspect_ratios=("16:9", "1:1", "9:16"),
    target_duration=60, duration_range=(20, 180), hook="reveal_tease", ending="cta",
    dialogue_policy="trim_pauses", grade="cool_tech",
    pacing=Pacing(shot_min=1.2, shot_max=5.0, cuts_per_minute=20, rhythm="steady", hook_max_seconds=3.0),
    selection=Selection(speech=0.35, motion=0.2, faces=0.05, quality=0.45, emotion=0.1, novelty=0.3),
    transitions=TransitionPolicy(allowed=("cut", "slideleft", "smoothleft", "circleopen"), default="cut", intensity=0.3, duration=0.35, max_per_minute=6),
    motion=MotionPolicy(punch_in="subtle", animated_zoom=True, punch_scale=1.1),
    typography=Typography(caption_style="clean_minimal", caption_position="bottom", section_labels=True, lower_thirds=True),
    music=MusicPolicy(genres=("minimal_tech", "chill_electronic", "synthwave"), moods=("sleek", "futuristic"), energy=0.5, bpm_range=(100, 124), bed_db_under_speech=-26, beat_sync=0.6),
    sfx=SfxPolicy(level="minimal", kinds=("click", "whoosh"), max_per_minute=4, gain_db=-18),
    thumbnail=ThumbnailPolicy(concepts=("clean_editorial", "cinematic", "bold_creator"), headline_case="title", accent="#60A5FA"),
    preview_palette=("#020617", "#60A5FA"), adaptation_rules=(_SPEECH_SAFE, _NO_FAKE_BROLL),
)

# ── Professional and specialised editing ─────────────────────────────────────

_t(
    id="startup_promo", name="Startup & Business Promo", category="professional",
    description="Problem → solution → proof → call to action, brand-aware titles and a confident corporate score.",
    creative_direction="Make the value obvious in one sentence, show it working, close with a clear next step.",
    platforms=("linkedin", "youtube", "instagram_feed"), default_aspect="16:9", aspect_ratios=("16:9", "1:1", "9:16"),
    target_duration=60, duration_range=(20, 150), hook="question", ending="cta",
    dialogue_policy="trim_pauses", grade="clean_bright",
    pacing=Pacing(shot_min=1.5, shot_max=6.0, cuts_per_minute=16, rhythm="steady", hook_max_seconds=3.0),
    selection=Selection(speech=0.5, motion=0.15, faces=0.15, quality=0.35, emotion=0.1, novelty=0.2),
    transitions=TransitionPolicy(allowed=("cut", "slideleft", "fade", "circleopen"), default="cut", intensity=0.25, duration=0.4, max_per_minute=4),
    motion=MotionPolicy(punch_in="subtle", punch_scale=1.08),
    typography=Typography(caption_style="clean_minimal", caption_position="bottom", title_card=True, section_labels=True, lower_thirds=True),
    music=MusicPolicy(genres=("corporate", "pop_instrumental", "chill_electronic"), moods=("confident", "uplifting"), energy=0.55, bpm_range=(100, 125), bed_db_under_speech=-26, beat_sync=0.4),
    sfx=SfxPolicy(level="minimal", kinds=("whoosh", "click"), max_per_minute=3, gain_db=-18),
    thumbnail=ThumbnailPolicy(concepts=("clean_editorial", "bold_creator", "cinematic"), headline_case="title", accent="#6366F1"),
    preview_palette=("#1E1B4B", "#6366F1"), adaptation_rules=(_SPEECH_SAFE, _NO_FAKE_BROLL),
)
_t(
    id="real_estate_showcase", name="Real Estate Showcase", category="professional",
    description="Exterior establish, room-by-room flow, smooth glides, clean room labels, warm bright grade.",
    creative_direction="Walk the buyer through the home in a natural order and leave them on the best view.",
    platforms=("youtube", "instagram_reels"), default_aspect="16:9", aspect_ratios=("16:9", "9:16"),
    target_duration=90, duration_range=(30, 240), hook="scenic_establish", ending="title_card",
    dialogue_policy="music_first", grade="clean_bright",
    pacing=Pacing(shot_min=2.0, shot_max=5.5, cuts_per_minute=16, rhythm="steady", hook_max_seconds=3.5),
    selection=Selection(speech=0.1, motion=0.15, faces=0.0, quality=0.55, emotion=0.05, novelty=0.4),
    transitions=TransitionPolicy(allowed=("cut", "dissolve", "smoothleft"), default="dissolve", intensity=0.4, duration=0.6, max_per_minute=6),
    motion=MotionPolicy(punch_in="none", animated_zoom=True, punch_scale=1.05),
    typography=Typography(caption_style="elegant_serif", caption_position="lower_third", title_card=True, section_labels=True),
    music=MusicPolicy(genres=("acoustic", "chill_electronic", "corporate"), moods=("warm", "elegant"), energy=0.4, bpm_range=(80, 110), bed_db_no_speech=-10, beat_sync=0.5),
    sfx=SfxPolicy(level="none", kinds=(), max_per_minute=0),
    thumbnail=ThumbnailPolicy(concepts=("clean_editorial", "cinematic", "bold_creator"), headline_case="title", accent="#CA8A04"),
    intensity=0.35, preview_palette=("#1C1917", "#CA8A04"), adaptation_rules=("Keep rooms grouped; never jump back to a room already shown.",),
)
_t(
    id="wedding_story", name="Wedding & Emotional Story", category="professional",
    description="Emotionally ordered moments, vows and speeches kept natural, soft film grade, music phrasing.",
    creative_direction="Tell the day as a feeling: anticipation, the vows, the joy; let real voices lead.",
    platforms=("youtube", "instagram_reels"), default_aspect="16:9", aspect_ratios=("16:9", "9:16"),
    target_duration=180, duration_range=(45, 600), hook="emotional_peak", ending="fade_out",
    dialogue_policy="preserve", grade="warm_film",
    pacing=Pacing(shot_min=2.0, shot_max=8.0, cuts_per_minute=12, rhythm="breathing", hook_max_seconds=5.0),
    selection=Selection(speech=0.35, motion=0.1, faces=0.35, quality=0.35, emotion=0.55, novelty=0.15),
    transitions=TransitionPolicy(allowed=("cut", "dissolve", "fadeblack", "fadewhite"), default="dissolve", intensity=0.45, duration=1.0, max_per_minute=4),
    motion=MotionPolicy(punch_in="none", animated_zoom=True, punch_scale=1.05, slow_motion=True),
    typography=Typography(caption_style="elegant_serif", caption_position="lower_third", title_card=True),
    music=MusicPolicy(genres=("cinematic_orchestral", "acoustic", "ambient"), moods=("romantic", "emotional"), energy=0.4, bpm_range=(60, 100), bed_db_under_speech=-24, bed_db_no_speech=-9, beat_sync=0.45),
    sfx=SfxPolicy(level="none", kinds=(), max_per_minute=0),
    thumbnail=ThumbnailPolicy(concepts=("cinematic", "clean_editorial", "bold_creator"), headline_case="title", accent="#F5D0A9"),
    intensity=0.35, preview_palette=("#292524", "#F5D0A9"), adaptation_rules=(_SPEECH_SAFE, "Vows and speeches stay unbroken where possible."),
)
_t(
    id="youtube_story", name="YouTube Intro-to-Story Edit", category="professional",
    description="Compelling hook, quick context, progression with visual resets every few seconds, satisfying ending.",
    creative_direction="Promise something in the first seconds, deliver it in escalating beats, and pay it off.",
    platforms=("youtube",), default_aspect="16:9", aspect_ratios=("16:9",),
    target_duration=300, duration_range=(60, 1200), hook="reveal_tease", ending="payoff",
    dialogue_policy="trim_pauses", grade="punchy",
    pacing=Pacing(shot_min=1.2, shot_max=7.0, cuts_per_minute=16, rhythm="varied", hook_max_seconds=4.0),
    selection=Selection(speech=0.45, motion=0.2, faces=0.2, quality=0.2, emotion=0.3, novelty=0.25),
    transitions=TransitionPolicy(allowed=("cut", "zoomin", "slideleft", "fadeblack"), default="cut", intensity=0.2, duration=0.3, max_per_minute=4),
    motion=MotionPolicy(punch_in="dynamic", punch_scale=1.12, speed_ramps=True, max_speed=1.4),
    typography=Typography(caption_style="bold_pop", caption_position="bottom", section_labels=True, max_words_per_caption=5),
    music=MusicPolicy(genres=("pop_instrumental", "chill_electronic", "hiphop"), moods=("curious", "upbeat"), energy=0.55, bpm_range=(90, 125), bed_db_under_speech=-26, beat_sync=0.35),
    sfx=SfxPolicy(level="moderate", kinds=("whoosh", "pop", "riser"), max_per_minute=5, gain_db=-16),
    thumbnail=ThumbnailPolicy(concepts=("bold_creator", "cinematic", "clean_editorial"), accent="#FACC15"),
    preview_palette=("#111827", "#FACC15"), adaptation_rules=(_SPEECH_SAFE,),
)

# ── Auto Edit: chosen from analysis when the user doesn't pick ──────────────

AUTO_TEMPLATE_ID = "auto"

# Not listed in the library: used for Trimmer exports (exact user ranges,
# clean cuts, natural colour, original audio only).
MANUAL_TEMPLATE = Template(
    id="manual_trim", name="Manual trim", category="professional",
    description="Exact ranges chosen in the Trimmer.", creative_direction="Keep exactly what the user chose.",
    platforms=("youtube",), default_aspect="16:9", aspect_ratios=("16:9", "9:16", "1:1", "4:5"),
    target_duration=60, duration_range=(0.5, 7200), hook="strongest_statement", ending="fade_out",
    dialogue_policy="music_first", grade="natural",
    pacing=Pacing(shot_min=0.2, shot_max=7200, cuts_per_minute=0),
    transitions=TransitionPolicy(allowed=("cut",), default="cut", intensity=0.0, max_per_minute=0),
    motion=MotionPolicy(punch_in="none"), typography=Typography(caption_style="none"),
    music=MusicPolicy(use_music=False, beat_sync=0.0), sfx=SfxPolicy(level="none", kinds=(), max_per_minute=0),
    free_ranges=True,
)


def resolve(template_id: str | None) -> Template | None:
    if template_id == MANUAL_TEMPLATE.id:
        return MANUAL_TEMPLATE
    return TEMPLATES.get(template_id or "")

CATEGORY_LABELS = {
    "creator": "Creator & social",
    "music": "Music-driven & cinematic",
    "professional": "Professional",
}


def list_templates() -> list[dict]:
    return [t.to_dict() for t in TEMPLATES.values()]


def get_template(template_id: str) -> Template:
    if template_id not in TEMPLATES:
        raise KeyError(template_id)
    return TEMPLATES[template_id]


def choose_auto_template(analysis: dict | None, goal: str | None = None, aspect: str | None = None) -> tuple[Template, str]:
    """
    Pick a template from footage signals when the user chose Auto Edit.
    Returns (template, reason). Deterministic so it is explainable and testable.
    """
    goal_map = {
        "tutorial": "educational_explainer", "ad": "startup_promo", "podcast": "podcast_viral_clips",
        "vlog": "lifestyle_vlog", "short": "viral_talking_head",
    }
    if goal and goal in goal_map:
        t = TEMPLATES[goal_map[goal]]
        return t, f"Chosen from the video goal '{goal}'."

    a = analysis or {}
    speech = float(a.get("speech_ratio", 0.0) or 0.0)
    motion = float(a.get("motion_mean", 0.0) or 0.0)
    faces = float(a.get("face_ratio", 0.0) or 0.0)
    duration = float((a.get("media") or {}).get("duration", 0.0) or 0.0)
    portrait = (aspect or "").startswith("9") or bool((a.get("media") or {}).get("portrait"))

    if speech >= 0.55 and faces >= 0.3:
        tid = "viral_talking_head" if portrait or duration <= 120 else "youtube_story"
        why = f"Mostly on-camera speech ({speech:.0%} of runtime has dialogue)."
    elif speech >= 0.55:
        tid = "faceless_documentary" if duration > 120 else "educational_explainer"
        why = f"Narration-led footage ({speech:.0%} speech) without a consistent on-screen speaker."
    elif motion >= 0.55:
        tid = "phonk_velocity" if portrait else "gaming_montage"
        why = f"High motion footage (motion score {motion:.2f}) with little dialogue suits a beat-driven montage."
    elif motion >= 0.3:
        tid = "travel_cinematic"
        why = f"Moderate movement and little dialogue ({speech:.0%}) suit a scenic montage."
    else:
        tid = "luxury_cinematic"
        why = "Calm, low-motion footage with little dialogue suits a slow cinematic treatment."
    return TEMPLATES[tid], why


def with_overrides(template: Template, *, intensity: float | None = None, aspect: str | None = None,
                   target_duration: float | None = None, captions: bool | None = None,
                   music: bool | None = None) -> Template:
    """Apply user-level overrides (precedence: user > template)."""
    t = template
    if intensity is not None:
        i = max(0.0, min(1.0, intensity))
        # Intensity scales density of cuts, transitions and effects around the template's own centre.
        scale = 0.6 + 0.8 * i  # 0.6x at 0, 1.4x at 1
        t = replace(
            t,
            intensity=i,
            pacing=replace(t.pacing, cuts_per_minute=round(t.pacing.cuts_per_minute * scale, 1)),
            transitions=replace(t.transitions, intensity=min(1.0, t.transitions.intensity * scale),
                                max_per_minute=round(t.transitions.max_per_minute * scale, 1)),
            sfx=replace(t.sfx, max_per_minute=round(t.sfx.max_per_minute * scale, 1)),
        )
    if aspect:
        t = replace(t, default_aspect=aspect)
    if target_duration:
        lo, hi = t.duration_range
        t = replace(t, target_duration=float(target_duration), duration_range=(min(lo, target_duration), max(hi, target_duration)))
    if captions is False:
        t = replace(t, typography=replace(t.typography, caption_style="none"))
    if music is False:
        t = replace(t, music=replace(t.music, use_music=False, beat_sync=0.0))
    return t
