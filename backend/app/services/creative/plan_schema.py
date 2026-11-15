"""
Versioned creative plan schema (v1).

The LLM (or the deterministic planner) fills this structure; `validator`
repairs it; `engine` renders it. Every major decision carries its source
timestamps and a reason. Stored on edit_plans.creative.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

PLAN_SCHEMA_VERSION = 1

Role = Literal[
    "hook", "context", "setup", "build", "action", "dialogue", "reaction", "broll",
    "reveal", "payoff", "cta", "ending", "support", "establishing",
]
Motion = Literal["none", "punch_in", "punch_out", "push_in", "pull_out", "pan_left", "pan_right"]
SUPPORTED_MOTIONS = {"none", "punch_in", "punch_out", "push_in", "pull_out", "pan_left", "pan_right"}


class TimelineItem(BaseModel):
    id: str
    shot_id: str
    source_start: float
    source_end: float
    speed: float = 1.0
    role: Role = "support"
    reason: str = ""
    transition_in: str = "cut"
    transition_duration: float = 0.0
    motion: Motion = "none"
    motion_scale: float = 1.0
    text_overlay: str | None = None
    emphasis_words: list[str] = Field(default_factory=list)
    beat_aligned: bool = False
    confidence: float = 0.75
    category: str = "keep"          # hook | keep | highlight | broll | payoff | ...
    keep_original_audio: bool = True
    audio_gain: float | None = None  # editor clip volume on the original audio (1.0 = unchanged)
    # Manual per-clip colour from the editor (1.0 = neutral), applied after the grade
    brightness: float | None = None
    contrast: float | None = None
    saturation: float | None = None
    segment_id: str | None = None   # edit_plan_segments.id once persisted
    # computed by validator
    timeline_start: float = 0.0
    timeline_end: float = 0.0

    @property
    def source_duration(self) -> float:
        return max(0.0, self.source_end - self.source_start)

    @property
    def out_duration(self) -> float:
        return self.source_duration / max(self.speed, 0.05)


class HookPlan(BaseModel):
    strategy: str
    description: str
    source_start: float | None = None
    source_end: float | None = None
    reason: str = ""


class NarrativeBeat(BaseModel):
    beat: str                       # e.g. "Hook", "Context", "Escalation", "Payoff"
    description: str
    item_ids: list[str] = Field(default_factory=list)


class MusicSection(BaseModel):
    label: str                      # intro | build | drop | breakdown | outro
    start: float                    # timeline seconds
    end: float


class MusicChoice(BaseModel):
    status: Literal["selected", "generated", "unavailable", "disabled", "pending"] = "pending"
    reason: str = ""
    track_id: str | None = None
    provider: str | None = None
    title: str | None = None
    artist: str | None = None
    license_name: str | None = None
    license_url: str | None = None
    attribution: str | None = None
    commercial_use: bool | None = None
    bpm: float | None = None
    start_offset: float = 0.0       # seconds into the track where the edit starts
    gain_under_speech_db: float = -22.0
    gain_no_speech_db: float = -10.0
    duck: bool = True
    ranking: list[dict] = Field(default_factory=list)


class MusicBrief(BaseModel):
    genres: list[str] = Field(default_factory=list)
    moods: list[str] = Field(default_factory=list)
    energy: float = 0.5
    bpm_range: list[int] = Field(default_factory=lambda: [90, 120])
    vocals_allowed: bool = False
    structure: list[MusicSection] = Field(default_factory=list)
    rationale: str = ""
    choice: MusicChoice = Field(default_factory=MusicChoice)


class BeatSyncPlan(BaseModel):
    strength: float = 0.5
    targets: list[str] = Field(default_factory=lambda: ["cuts"])  # cuts | transitions | text | accents
    aligned_cuts: int = 0
    total_cuts: int = 0
    skipped_for_speech: int = 0
    notes: str = ""


class SoundCue(BaseModel):
    time: float                     # timeline seconds
    kind: str                       # whoosh | impact | riser | pop | ...
    gain_db: float = -14.0
    reason: str = ""
    asset_id: str | None = None
    asset_title: str | None = None
    license_name: str | None = None


class TextEvent(BaseModel):
    kind: Literal["title_card", "section_label", "lower_third", "callout", "cta"]
    start: float                    # timeline seconds
    duration: float
    text: str
    subtext: str | None = None


class TypographyPlan(BaseModel):
    caption_style: str = "clean_minimal"
    caption_position: str = "bottom"
    uppercase: bool = False
    emphasis: bool = True
    max_words_per_caption: int = 6
    burn_captions: bool = True
    progress_bar: bool = False
    events: list[TextEvent] = Field(default_factory=list)
    accent_color: str = "#FFD400"
    font_family: str | None = None


class VisualPlan(BaseModel):
    grade: str = "natural"
    grade_strength: float = 0.6
    notes: str = ""


class EndingPlan(BaseModel):
    strategy: str
    description: str
    item_id: str | None = None


class ThumbnailConcept(BaseModel):
    id: str
    style: str                      # bold_creator | clean_editorial | cinematic | ...
    headline: str
    frame_time: float               # source seconds
    shot_id: str | None = None
    emotion: str = ""
    composition: str = ""
    rationale: str = ""
    position: str = "auto"          # headline placement: auto | left | right | top | bottom | center


class OutputSpec(BaseModel):
    aspect: str = "16:9"
    width: int = 1920
    height: int = 1080
    fps: int = 30
    platform: str | None = None
    target_duration: float = 60.0
    min_duration: float = 5.0
    max_duration: float = 600.0
    # "fill" crops the picture to fill the frame; "fit"/None keeps it whole (blurred fill when shapes differ)
    fit: str | None = None


class CreativePlan(BaseModel):
    schema_version: int = PLAN_SCHEMA_VERSION
    template_id: str
    template_name: str = ""
    template_reason: str = ""
    llm_generated: bool = False
    planner: str = "deterministic"   # deterministic | llm | llm+repair
    creative_direction: str
    adaptation_notes: list[str] = Field(default_factory=list)
    hook: HookPlan
    narrative: list[NarrativeBeat] = Field(default_factory=list)
    timeline: list[TimelineItem]
    pacing_notes: str = ""
    music: MusicBrief = Field(default_factory=MusicBrief)
    beat_sync: BeatSyncPlan = Field(default_factory=BeatSyncPlan)
    sound_design: list[SoundCue] = Field(default_factory=list)
    typography: TypographyPlan = Field(default_factory=TypographyPlan)
    visual: VisualPlan = Field(default_factory=VisualPlan)
    storytelling_devices: list[str] = Field(default_factory=list)
    ending: EndingPlan
    thumbnail_concepts: list[ThumbnailConcept] = Field(default_factory=list)
    output: OutputSpec = Field(default_factory=OutputSpec)
    keep_original_audio: bool = True
    user_instructions: str | None = None
    validation: dict = Field(default_factory=dict)

    def total_duration(self) -> float:
        return self.timeline[-1].timeline_end if self.timeline else 0.0


# Compact JSON shape shown to the LLM (it fills creative fields; the engine
# computes timeline positions, music choice and validation itself).
LLM_PLAN_SHAPE = {
    "creative_direction": "string — the concept and why it fits THIS footage",
    "hook": {"strategy": "string", "description": "what is on screen in the first 1-3s", "source_start": 0.0, "source_end": 0.0, "reason": "string"},
    "narrative": [{"beat": "Hook|Context|Build|Payoff|...", "description": "string", "item_ids": ["c1"]}],
    "timeline": [{
        "id": "c1", "shot_id": "<shot id from the list>", "source_start": 0.0, "source_end": 0.0,
        "speed": 1.0, "role": "hook|context|setup|build|action|dialogue|reaction|broll|reveal|payoff|cta|ending|support|establishing",
        "reason": "why this moment, with its timestamp", "transition_in": "cut|<allowed transition>",
        "transition_duration": 0.0, "motion": "none|punch_in|punch_out|push_in|pull_out|pan_left|pan_right",
        "motion_scale": 1.0, "text_overlay": "optional short on-screen text", "emphasis_words": ["word"],
        "confidence": 0.8, "category": "hook|keep|highlight|broll|payoff",
    }],
    "pacing_notes": "where it is fast, where it breathes, why",
    "music": {"genres": ["..."], "moods": ["..."], "energy": 0.5, "bpm_range": [90, 120], "rationale": "string"},
    "beat_sync": {"strength": 0.5, "targets": ["cuts", "text", "accents"], "notes": "which moments land on beats"},
    "sound_design": [{"time": 0.0, "kind": "whoosh|impact|riser|pop|click|boom|swell|ambience", "reason": "string"}],
    "typography": {"events": [{"kind": "title_card|section_label|lower_third|callout|cta", "start": 0.0, "duration": 2.0, "text": "string"}]},
    "visual": {"grade": "string", "notes": "string"},
    "storytelling_devices": ["open loop at 0:02 resolved at 0:41", "..."],
    "ending": {"strategy": "string", "description": "string", "item_id": "c9"},
    "thumbnail_concepts": [{"id": "t1", "style": "bold_creator|clean_editorial|cinematic", "headline": "2-4 words", "frame_time": 0.0, "shot_id": "<id>", "emotion": "string", "composition": "string", "rationale": "string"}],
}
