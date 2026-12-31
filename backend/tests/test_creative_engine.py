"""Creative engine: templates, analysis signals, planner, validator, beats, render graph, thumbnails, e2e."""

import os
import shutil
import subprocess
import uuid

import numpy as np
import pytest

from app.services.creative import templates as tpl
from app.services.creative.analysis import (
    frame_signals, envelope_db, silence_ranges, build_shots, hook_text_score, summarize, merge_ranges,
)
from app.services.creative.plan_schema import CreativePlan, TimelineItem
from app.services.creative.planner import PlanContext, deterministic_plan, plan_to_segments, revise_deterministic
from app.services.creative.validator import validate_and_repair, compute_timeline_positions, PlanInvalid, snap_out_of_words
from app.services.creative import beats, render_graph as rg, music as mus, captions_ass, preferences


# ── fixtures ────────────────────────────────────────────────────────────────

def _transcript():
    lines = ["Here's the secret nobody tells you about editing", "Most people cut way too late",
             "Watch what happens when we cut on the beat", "This is the biggest mistake I made",
             "So stop waiting and start cutting today"]
    out = []
    for k, line in enumerate(lines):
        s = 0.5 + k * 4.0
        toks = line.split()
        step = 3.0 / len(toks)
        out.append({"start": s, "end": s + 3.0, "text": line,
                    "words": [{"start": round(s + j * step, 3), "end": round(s + (j + 0.9) * step, 3), "text": w}
                              for j, w in enumerate(toks)]})
    return out


def _analysis(speech=True, n=4, dur=6.0, motion=0.3, fps=30.0):
    shots = []
    for i in range(n):
        s, e = i * dur, (i + 1) * dur
        shots.append({
            "id": str(uuid.UUID(int=i + 1)), "index": i + 1, "start": s, "end": e, "duration": dur,
            "usable_start": s, "usable_end": e, "motion": motion + 0.1 * (i % 2), "motion_peak_t": s + dur / 2,
            "sharpness": 0.7, "brightness": 0.5, "quality": 0.7, "audio_energy": 0.5,
            "speech_coverage": 0.6 if speech else 0.0, "text": "", "word_count": 0, "sentences": [],
            "faces": 0.5 if speech else None, "face_center_x": 0.5 if speech else None, "emotion": 0.4,
            "hook_text_score": 0.2, "flags": [], "treatments": [],
            "role_hint": "dialogue" if speech else "action", "description": "", "tags": [],
        })
    return {"version": 2, "media": {"duration": n * dur, "fps": fps, "has_audio": True, "display_width": 1920,
                                    "display_height": 1080}, "shots": shots, "speech_ranges": [], "silences": [],
            "audio_peaks": [], "hook_candidates": [], "speech_ratio": 0.75 if speech else 0.0,
            "motion_mean": motion, "face_ratio": 0.5 if speech else 0.0, "content_type": "talking_head" if speech else "action",
            "mood": "balanced", "face_detection": False}


def _ctx(template_id, speech=True, **opts):
    return PlanContext(video_id="v", title="Cut on the beat", analysis=_analysis(speech=speech),
                       transcript=_transcript() if speech else [], template=tpl.get_template(template_id), options=opts)


# ── templates ───────────────────────────────────────────────────────────────

def test_at_least_24_templates_with_valid_config():
    assert len(tpl.TEMPLATES) >= 24
    for t in tpl.TEMPLATES.values():
        assert t.default_aspect in t.aspect_ratios
        assert set(t.transitions.allowed) <= tpl.SUPPORTED_TRANSITIONS
        assert t.grade in tpl.SUPPORTED_GRADES
        assert t.typography.caption_style in tpl.SUPPORTED_CAPTION_STYLES
        assert set(t.sfx.kinds) <= tpl.SUPPORTED_SFX
        assert t.pacing.shot_min < t.pacing.shot_max
        d = t.to_dict()
        assert d["id"] == t.id and isinstance(d["music"]["genres"], list)


def test_templates_are_materially_different():
    sigs = {(t.pacing.cuts_per_minute, t.grade, t.typography.caption_style, t.dialogue_policy, t.transitions.allowed)
            for t in tpl.TEMPLATES.values()}
    assert len(sigs) == len(tpl.TEMPLATES)


def test_auto_template_choice_is_explainable():
    t, why = tpl.choose_auto_template(_analysis(speech=True))
    assert t.dialogue_policy != "music_first" and why
    t2, _ = tpl.choose_auto_template(_analysis(speech=False, motion=0.7))
    assert t2.dialogue_policy == "music_first"
    t3, why3 = tpl.choose_auto_template({}, goal="tutorial")
    assert t3.id == "educational_explainer" and "goal" in why3


def test_overrides_respect_user_precedence():
    t = tpl.with_overrides(tpl.get_template("gaming_montage"), intensity=0.0, captions=False, music=False)
    assert t.typography.caption_style == "none" and not t.music.use_music
    assert t.pacing.cuts_per_minute < tpl.get_template("gaming_montage").pacing.cuts_per_minute


# ── analysis signals ────────────────────────────────────────────────────────

def test_frame_signals_detect_motion_and_brightness():
    still = np.full((5, 36, 64), 120, np.uint8)
    moving = np.stack([np.roll(np.tile(np.arange(64, dtype=np.uint8) * 4, (36, 1)), k * 8, axis=1) for k in range(5)])
    assert frame_signals(still)["motion"].max() == 0
    assert frame_signals(moving)["motion"][1:].mean() > 10
    assert abs(frame_signals(still)["brightness"][0] - 120 / 255) < 1e-3


def test_audio_envelope_and_silence():
    rate = 8000
    tone = 0.5 * np.sin(np.linspace(0, 2 * np.pi * 440 * 2, rate * 2))
    pcm = np.concatenate([tone, np.zeros(rate * 2), tone]).astype(np.float32)
    env = envelope_db(pcm, rate, 0.25)
    sil = silence_ranges(env)
    assert len(sil) == 1 and 1.9 <= sil[0][0] <= 2.1 and 3.9 <= sil[0][1] <= 4.1


def test_build_shots_flags_black_and_speech():
    times = np.arange(0, 10, 0.5) + 0.25
    frames = np.zeros((20, 36, 64), np.uint8)
    frames[10:] = 140
    sig = frame_signals(frames)
    scenes = [{"id": "a", "scene_number": 1, "start_time": 0, "end_time": 5}, {"id": "b", "scene_number": 2, "start_time": 5, "end_time": 10}]
    shots = build_shots(scenes, times, sig, np.full(40, -20.0), [{"start": 5.5, "end": 9.0, "text": "Why does this work?"}])
    assert "black" in shots[0]["flags"] and shots[1]["speech_coverage"] > 0.6
    assert summarize(shots, merge_ranges([[5.5, 9.0]]), 10)["speech_ratio"] > 0.3


def test_hook_text_score_prefers_punchy_lines():
    assert hook_text_score("Why nobody tells you the biggest mistake?") > hook_text_score("and then we went home")


# ── planner + validator ─────────────────────────────────────────────────────

@pytest.mark.parametrize("tid", ["viral_talking_head", "podcast_viral_clips", "educational_explainer", "wedding_story"])
def test_speech_templates_never_cut_inside_sentences(tid):
    ctx = _ctx(tid, target_duration=14)
    plan, rep = validate_and_repair(deterministic_plan(ctx), ctx.analysis, ctx.template, ctx.transcript)
    for it in plan.timeline:
        for seg in ctx.transcript:
            for t in (it.source_start, it.source_end):
                assert not (seg["start"] + 0.06 < t < seg["end"] - 0.06), (tid, it.id, t)
    assert plan.timeline[0].role == "hook" and plan.creative_direction


@pytest.mark.parametrize("tid", ["phonk_velocity", "gaming_montage", "travel_cinematic", "luxury_cinematic"])
def test_music_templates_fill_target_and_respect_transitions(tid):
    ctx = _ctx(tid, speech=False, target_duration=18)
    plan, rep = validate_and_repair(deterministic_plan(ctx), ctx.analysis, ctx.template, ctx.transcript)
    assert plan.total_duration() >= 12
    allowed = set(ctx.template.transitions.allowed) | {"cut"}
    assert all(i.transition_in in allowed for i in plan.timeline)
    assert plan.timeline[0].transition_in == "cut"


def test_templates_produce_different_edits_for_same_footage():
    a = deterministic_plan(_ctx("phonk_velocity", speech=False, target_duration=18))
    b = deterministic_plan(_ctx("luxury_cinematic", speech=False, target_duration=18))
    assert len(a.timeline) > len(b.timeline)
    assert a.visual.grade != b.visual.grade


def test_validator_repairs_bad_llm_output():
    ctx = _ctx("viral_talking_head")
    sid = ctx.analysis["shots"][0]["id"]
    raw = deterministic_plan(ctx).model_dump()
    raw["timeline"] = [
        {"id": "c1", "shot_id": sid, "source_start": -3, "source_end": 2.2, "transition_in": "zoomin", "speed": 0.2, "motion": "spin"},
        {"id": "c1", "shot_id": "nope", "source_start": 50, "source_end": 51},
        {"id": "c3", "shot_id": sid, "source_start": 1.0, "source_end": 1.1},
    ]
    plan, rep = validate_and_repair(raw, ctx.analysis, ctx.template, ctx.transcript)
    assert len(plan.timeline) == 1
    it = plan.timeline[0]
    assert it.source_start >= 0 and it.transition_in == "cut" and it.speed >= 0.85 and it.motion == "none"
    assert rep["fixed"]


def test_validator_rejects_empty_plan():
    ctx = _ctx("viral_talking_head")
    raw = deterministic_plan(ctx).model_dump()
    raw["timeline"] = [{"id": "x", "shot_id": "missing", "source_start": 999, "source_end": 1000}]
    with pytest.raises(PlanInvalid):
        validate_and_repair(raw, ctx.analysis, ctx.template, ctx.transcript)


def test_validator_enforces_max_duration():
    ctx = _ctx("viral_talking_head", target_duration=14)
    plan = deterministic_plan(ctx)
    plan.output.max_duration = 6
    plan, rep = validate_and_repair(plan, ctx.analysis, ctx.template, ctx.transcript)
    assert plan.total_duration() <= 6.2


def test_timeline_positions_account_for_transitions():
    items = [TimelineItem(id="a", shot_id="s", source_start=0, source_end=4),
             TimelineItem(id="b", shot_id="s", source_start=5, source_end=9, transition_in="fade", transition_duration=1.0),
             TimelineItem(id="c", shot_id="s", source_start=10, source_end=12, speed=2.0)]
    assert compute_timeline_positions(items) == pytest.approx(8.0)
    assert items[1].timeline_start == pytest.approx(3.0)


def test_snap_out_of_words():
    tr = _transcript()
    w = tr[0]["words"][1]
    mid = (w["start"] + w["end"]) / 2
    assert snap_out_of_words(mid, tr, edge="end", sentence_safe=False, lo=0, hi=100) == pytest.approx(w["end"])
    assert snap_out_of_words(mid, tr, edge="start", sentence_safe=True, lo=0, hi=100) == pytest.approx(tr[0]["start"])


def test_plan_to_segments_explains_cuts():
    ctx = _ctx("phonk_velocity", speech=False, target_duration=8)
    plan, _ = validate_and_repair(deterministic_plan(ctx), ctx.analysis, ctx.template, ctx.transcript)
    rows = plan_to_segments(plan, ctx.analysis)
    keeps = [r for r in rows if r["action"] == "keep"]
    cuts = [r for r in rows if r["action"] == "cut"]
    assert len(keeps) == len(plan.timeline) and cuts and all(r["reason"] and r["category"] for r in cuts)


def test_rule_revisions_are_targeted():
    ctx = _ctx("youtube_story", target_duration=18)
    plan, _ = validate_and_repair(deterministic_plan(ctx), ctx.analysis, ctx.template, ctx.transcript)
    p2, changes = revise_deterministic(plan, "No transitions please and remove captions", ctx)
    assert all(i.transition_in == "cut" for i in p2.timeline)
    assert p2.typography.caption_style == "none"
    assert [i.id for i in p2.timeline] == [i.id for i in plan.timeline]  # untouched selection preserved
    p3, _ = revise_deterministic(plan, 'Change the thumbnail headline to "Cut Smarter"', ctx)
    assert all(c.headline == "Cut Smarter" for c in p3.thumbnail_concepts)


# ── beats ───────────────────────────────────────────────────────────────────

def test_tempo_estimate_from_click_track():
    sr, hop = 22050, 512
    bpm = 120
    env = np.zeros(int(20 * sr / hop))
    for k in range(40):
        env[int(k * 0.5 * sr / hop)] = 1.0
    assert abs(beats.estimate_tempo(env, sr, hop) - bpm) < 4
    tracked = beats.track_beats(env, 120.0, sr, hop)
    assert len(tracked) >= 38 and abs(np.diff(tracked).mean() - 0.5) < 0.03


def test_beat_alignment_skips_speech():
    grid = beats.BeatGrid(bpm=120, beats=[i * 0.5 for i in range(60)], downbeats=[i * 2.0 for i in range(15)],
                          sections=[], duration=30, method="test")
    items = [TimelineItem(id="a", shot_id="s", source_start=0, source_end=3.8),
             TimelineItem(id="b", shot_id="s2", source_start=10, source_end=14)]
    st = beats.align_cuts_to_beats(items, grid, 0.0, 1.0, [], {"s": (0, 8), "s2": (10, 20)})
    assert st["aligned"] == 1 and items[0].source_end == pytest.approx(4.0)
    items2 = [TimelineItem(id="a", shot_id="s", source_start=0, source_end=3.8),
              TimelineItem(id="b", shot_id="s2", source_start=10, source_end=14)]
    speech = [{"start": 3.5, "end": 4.5, "text": "hello there", "words": [{"start": 3.5, "end": 4.5, "text": "hello"}]}]
    st2 = beats.align_cuts_to_beats(items2, grid, 0.0, 1.0, speech, {"s": (0, 8), "s2": (10, 20)})
    assert st2["aligned"] == 0 and st2["skipped_speech"] == 1


# ── footage-relative target + montage structure ─────────────────────────────

def _long_analysis(n=7, dur=3.6, motion=0.6):
    a = _analysis(speech=False, n=n, dur=dur, motion=motion)
    for i, sh in enumerate(a["shots"]):
        sh["motion"] = round(0.4 + 0.08 * i, 3)
    return a


def test_target_is_relative_to_short_footage():
    from app.services.creative.planner import footage_target
    a = _long_analysis()
    src = a["media"]["duration"]  # ~25s, shorter than the 60s template target
    auto = tpl.get_template("automotive_cinematic")
    tgt, why = footage_target(auto, src, a)
    assert 8 <= tgt <= 0.6 * src and "music-led" in why
    phonk, _ = footage_target(tpl.get_template("phonk_velocity"), src, a)
    assert 8 <= phonk <= 0.6 * src
    talk, _ = footage_target(tpl.get_template("viral_talking_head"), 40.0, _analysis(speech=True))
    assert 0.6 * 40 <= talk <= 0.8 * 40
    assert footage_target(auto, src, a, explicit=18)[0] == 18          # explicit user target wins
    assert footage_target(auto, 600.0, a)[0] <= auto.target_duration   # long footage: template caps it


def test_montage_cuts_substantially_with_structure_and_reasons():
    a = _long_analysis()
    ctx = PlanContext(video_id="v", title="BMW", analysis=a, transcript=[], template=tpl.get_template("automotive_cinematic"), options={})
    plan, _ = validate_and_repair(deterministic_plan(ctx), a, ctx.template, [])
    src = a["media"]["duration"]
    assert plan.total_duration() <= 0.65 * src
    roles = [i.role for i in plan.timeline]
    assert roles[0] == "hook" and "reveal" in roles and roles[-1] in ("ending", "payoff")
    assert plan.timeline[0].out_duration <= 2.05
    assert all(x.shot_id != y.shot_id for x, y in zip(plan.timeline, plan.timeline[1:]))
    rows = plan_to_segments(plan, a, [])
    cuts = [r for r in rows if r["action"] == "cut"]
    assert sum(r["end_ts"] - r["start_ts"] for r in cuts) >= 0.3 * src and all(r["reason"] for r in cuts)
    assert any("kept" in n for n in plan.adaptation_notes) and any("Drop" in n for n in plan.adaptation_notes)
    kinds = {c.kind for c in plan.sound_design}
    assert {"riser", "impact"} <= kinds


# ── beat re-timing ──────────────────────────────────────────────────────────

def test_beats_per_shot_by_section():
    p = 0.5
    assert beats.beats_per_shot("build", 0.0, 0.5, p, 0.4, planned=2.1) == 4
    assert beats.beats_per_shot("build", 0.9, 0.5, p, 0.4, planned=3.5) <= 4
    assert beats.beats_per_shot("action", 0.0, 0.5, p, 0.4, planned=0.6) == 2   # post-drop shots hold at least 2 beats (no single-beat flicker)
    assert beats.beats_per_shot("action", 0.0, 0.5, p, 1.0, planned=0.6) == 2   # 1 beat too short for the template
    assert beats.beats_per_shot("payoff", 0.0, 0.5, p, 0.4, planned=2.0) == 4


def test_retime_puts_every_cut_on_the_beat_and_is_speech_safe():
    grid = beats.BeatGrid(bpm=120, beats=[i * 0.5 for i in range(80)], downbeats=[i * 2.0 for i in range(20)],
                          sections=[], duration=40, method="test")
    roles = ["hook", "build", "build", "reveal", "action", "action", "payoff"]
    items = [TimelineItem(id=f"c{k}", shot_id=f"s{k}", source_start=k * 10.0, source_end=k * 10.0 + ln, role=r)
             for k, (r, ln) in enumerate(zip(roles, [1.7, 2.3, 1.3, 0.8, 0.7, 0.55, 2.2]))]
    bounds = {f"s{k}": (k * 10.0, k * 10.0 + 6.0) for k in range(len(roles))}
    st = beats.retime_to_beats(items, grid, 0.0, 1.0, [], bounds)
    assert st["aligned"] == len(items) - 1
    for it in items[1:]:
        assert abs(it.timeline_start / 0.5 - round(it.timeline_start / 0.5)) < 0.02, it.timeline_start
    assert items[1].out_duration > items[4].out_duration       # build holds longer than post-drop
    speech = [{"start": 20.0, "end": 21.0, "text": "line", "words": []}]
    items2 = [TimelineItem(id="a", shot_id="s0", source_start=0, source_end=1.7, role="hook"),
              TimelineItem(id="b", shot_id="s2", source_start=20.0, source_end=21.3, role="build"),
              TimelineItem(id="c", shot_id="s3", source_start=30.0, source_end=31.0, role="payoff")]
    before = items2[1].source_end
    st2 = beats.retime_to_beats(items2, grid, 0.0, 1.0, speech, bounds, speech_safe=True)
    assert st2["skipped_speech"] == 1 and items2[1].source_end == before


def test_ramp_and_fx_filters_are_argv():
    assert rg.ramp_setpts(2.0, 1.4) and rg.ramp_setpts(2.0, 1.0) is None
    args = rg.clip_args("in.mp4", "o.mp4", start=0, end=2, speed=1.4, W=1920, H=1080, fps=30, src_w=1920, src_h=1080,
                        has_audio=False, keep_audio=True, motion="none", motion_scale=1.0, grade="cool_tech",
                        grade_strength=0.6, focus_x=None, fx={"ramp": True, "whip": True, "flash": True,
                                                              "pulses": [0.5], "shakes": [0.0]})
    g = args[args.index("-filter_complex") + 1]
    assert "zoompan" in g and "color=white" in g and "setpts='" in g and "sin(on" in g
    fa = rg.final_args("a.mp4", "o.mp4", duration=10, W=1920, H=1080, ass_path=None, fonts_dir=None, music_path=None,
                       music_offset=0, music_speech=[], music_gain_speech_db=-20, music_gain_free_db=-8, keep_dialogue=True,
                       sfx=[], logo_path=None, progress_bar=False, accent="#fff", end_fade=0.8, letterbox=2.39, grain=5, vignette=0.3)
    fg = fa[fa.index("-filter_complex") + 1]
    assert "drawbox" in fg and "noise=alls=5" in fg and "vignette" in fg


# ── music licensing + ranking ───────────────────────────────────────────────

def test_cc_license_flags():
    assert mus.cc_license_flags("http://creativecommons.org/licenses/by-nc-sa/3.0/")["commercial"] is False
    assert mus.cc_license_flags("http://creativecommons.org/licenses/by/4.0/")["commercial"] is True
    assert mus.cc_license_flags("https://creativecommons.org/publicdomain/zero/1.0/")["attribution"] is False


def test_ranking_excludes_non_commercial_and_explains():
    good = mus.TrackCandidate(provider="local", provider_track_id="1", title="Drive", license_name="CC BY",
                              commercial_use=True, genre="phonk", moods=["aggressive"], energy=0.9, bpm=140,
                              duration=120, instrumental=True, local_path=__file__)
    nc = mus.TrackCandidate(provider="jamendo", provider_track_id="2", title="NC", license_name="CC BY-NC",
                            commercial_use=False, genre="phonk", energy=0.9, bpm=140, duration=120, audio_url="http://x")
    ranked = mus.rank_tracks([nc, good], {"genres": ["phonk"], "moods": ["aggressive"], "energy": 0.9, "bpm_range": [120, 160]},
                             {"duration": 30, "speech_ratio": 0})
    assert ranked[0]["track"].title == "Drive" and ranked[0]["reasons"]
    assert ranked[1]["eligible"] is False and "commercial" in ranked[1]["ineligible_reason"]


def test_style_memory_hints():
    m = {}
    for _ in range(4):
        m = preferences.record(m, "cut", "silence", "rejected")
    assert any("pauses" in h for h in preferences.hints(m))
    assert preferences.hints(preferences.record({}, "cut", "silence", "rejected")) == []


# ── render graph / captions ─────────────────────────────────────────────────

def test_grade_and_clip_args_are_argv_lists():
    args = rg.clip_args("in.mp4", "out.mp4", start=1, end=3, speed=1.5, W=1080, H=1920, fps=30, src_w=1920, src_h=1080,
                        has_audio=False, keep_audio=True, motion="push_in", motion_scale=1.1, grade="teal_orange",
                        grade_strength=0.6, focus_x=None)
    assert isinstance(args, list) and "-filter_complex" in args
    graph = args[args.index("-filter_complex") + 1]
    assert "zoompan" in graph and "colorbalance" in graph
    # 16:9 into 9:16 fills the frame with a centre crop — never a blurred / padded background
    assert "blur" not in graph and "pad=" not in graph and "crop=1080:1920" in graph
    assert "anullsrc" in " ".join(args)
    assert rg.atempo_chain(3.0) == ["atempo=2.0", "atempo=1.5"]


def test_assembly_offsets_and_duck_expr():
    starts = rg.assembly_offsets([4, 4, 2], [("cut", 0), ("fade", 1.0), ("cut", 0)])
    assert starts == [0.0, 3.0, 7.0]
    assert "pow(10" in rg.duck_volume_expr([[1, 2]], -22, -10)
    quoted = rg.filter_path("C:\\a b\\x.ass")
    # abspath() prefixes the working directory on POSIX, so check the escaping only
    assert quoted.startswith("'") and quoted.endswith("C\\:/a b/x.ass'")


def test_ass_captions_contain_words_and_emphasis():
    ctx = _ctx("viral_talking_head", target_duration=14)
    plan, _ = validate_and_repair(deterministic_plan(ctx), ctx.analysis, ctx.template, ctx.transcript)
    compute_timeline_positions(plan.timeline)
    ass = captions_ass.build_ass(plan, ctx.transcript, 1080, 1920)
    assert "PlayResX: 1080" in ass and "Dialogue:" in ass and "\\c&H" in ass


# ── real ffmpeg end-to-end (skipped when ffmpeg is unavailable) ────────────

FFMPEG = os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg")


@pytest.mark.skipif(not FFMPEG, reason="ffmpeg not installed")
@pytest.mark.parametrize("tid", ["viral_talking_head", "phonk_velocity"])
def test_end_to_end_render(tmp_path, tid, monkeypatch):
    from app.config import settings
    from app.services.creative.analysis import analyze_video
    from app.services.creative.engine import render_plan, RenderInputs
    from app.services.creative.media_probe import probe
    from app.services.creative import audio_synth, sfx
    from app.services.creative.thumbnail_designer import design_concepts

    monkeypatch.setattr(settings, "ffmpeg_bin", FFMPEG)
    try:
        import cv2  # noqa: F401
        if not hasattr(cv2, "CascadeClassifier"):  # some cv2 builds ship without the Haar API
            from app.services.creative import analysis as an_mod
            monkeypatch.setattr(an_mod, "detect_faces", lambda *a, **k: {})
    except ImportError:
        pass
    src = str(tmp_path / "src.mp4")
    subprocess.run([FFMPEG, "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=12",
                    "-f", "lavfi", "-i", "sine=f=220:d=12:sample_rate=48000", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", src], check=True)
    media = probe(src)
    scenes = [{"id": str(uuid.UUID(int=i + 1)), "scene_number": i + 1, "start_time": i * 4.0, "end_time": (i + 1) * 4.0} for i in range(3)]
    tr = [t for t in _transcript() if t["end"] <= 12]
    analysis = analyze_video(src, scenes, tr, media.to_dict())
    ctx = PlanContext(video_id="v", title="Test", analysis=analysis, transcript=tr, template=tpl.get_template(tid),
                      options={"target_duration": 8})
    plan, _ = validate_and_repair(deterministic_plan(ctx), analysis, ctx.template, tr)
    plan.output.width, plan.output.height = (360, 640) if plan.output.height > plan.output.width else (640, 360)
    bed = audio_synth.write_bed(str(tmp_path / "bed.wav"), plan.total_duration() + 3, 110, 0.6)
    cues, _ = sfx.resolve_cues([c.model_dump() for c in plan.sound_design], str(tmp_path))
    out = str(tmp_path / "out.mp4")
    rep = render_plan(RenderInputs(source_path=src, plan=plan, media=media, analysis=analysis, transcript=tr,
                                   tmpdir=str(tmp_path), out_path=out, music_path=bed, sfx=cues))
    assert rep["ok"] and os.path.getsize(out) > 10_000
    thumbs = design_concepts(src, 12.0, [c.model_dump() for c in plan.thumbnail_concepts], str(tmp_path))
    assert len(thumbs) >= 3 and all(m["width"] == 1280 and m["safe_margins"] for _, m in thumbs)
