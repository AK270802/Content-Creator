"""
Deterministic render engine: executes a validated CreativePlan.

  1. clip pass     each timeline item → normalised clip (render_graph.clip_args)
  2. assembly      cuts via stream copy, transitions via xfade/acrossfade
  3. graphics+mix  ASS captions/titles, progress bar, logo, music bed with
                   dialogue ducking, SFX, loudness normalisation, final encode
  4. validation    output_validation — failures raise, so a broken file is
                   never reported as complete

The AI decides; this module only executes. Every subprocess gets an argv
list (no shell). Temporary files live in the caller's tmpdir.
"""

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass, field
from typing import Callable

from loguru import logger

from app.config import settings
from app.services.creative import render_graph as rg
from app.services.creative.captions_ass import build_ass
from app.services.creative.media_probe import MediaInfo, probe
from app.services.creative.output_validation import validate_output
from app.services.creative.plan_schema import CreativePlan
from app.services.creative import templates as tpl
from app.services.creative.validator import compute_timeline_positions


class RenderCancelled(Exception):
    pass


class RenderFailed(Exception):
    pass


@dataclass
class RenderInputs:
    source_path: str
    plan: CreativePlan
    media: MediaInfo
    analysis: dict
    transcript: list[dict]
    tmpdir: str
    out_path: str
    music_path: str | None = None
    music_offset: float = 0.0
    sfx: list[dict] = field(default_factory=list)
    logo_path: str | None = None
    video_bitrate: str | None = None
    beat_times: list[float] = field(default_factory=list)   # music beats in timeline seconds
    progress: Callable[[str, int], None] = lambda stage, pct: None
    cancelled: Callable[[], bool] = lambda: False


def _run(args: list[str], what: str, timeout: int | None = None) -> None:
    t0 = time.time()
    res = subprocess.run(args, capture_output=True, text=True, timeout=timeout or settings.render_timeout_s)
    if res.returncode != 0:
        err = (res.stderr or "").strip()
        if res.returncode in (-9, 137) or not err:
            # Killed by the OS (almost always out of memory). Not a bad plan, so raise a
            # retryable error: the task retries once memory is free (e.g. another render ended).
            raise RuntimeError(
                f"{what} was stopped by the server (exit {res.returncode}) — most likely it ran out of memory. "
                "It will retry automatically; exporting at 1080p uses far less memory than 4K.")
        raise RenderFailed(f"{what} failed (exit {res.returncode}): {err[-1500:]}")
    logger.debug(f"{what} ok in {time.time() - t0:.1f}s")


def _assemble_batched(paths: list[str], durs: list[float], trans: list[tuple[str, float]], out: str,
                      fps: int, tmpdir: str, pixels: int, depth: int = 0) -> str:
    """
    Join clips with their transitions without opening every clip at once.

    One ffmpeg graph over all clips keeps a decoder + frame buffers per input;
    at 4K with ~14 clips that is 4-5 GB and the OS kills ffmpeg. Instead join
    small groups (4 clips at >1080p, 8 otherwise), then join the groups —
    the transition INTO each group's first clip is applied at that level, so
    the result is the same edit. Peak memory now depends on the batch size.
    """
    batch = 4 if pixels > 1920 * 1080 else 8
    n = len(paths)
    if n <= batch:
        _run(rg.assembly_args(paths, durs, trans, out, fps=fps), "assembly" if depth == 0 else f"assembly (level {depth})")
        return out
    parts, part_durs, part_trans = [], [], []
    for gi, start in enumerate(range(0, n, batch)):
        idx = list(range(start, min(start + batch, n)))
        if len(idx) == 1:
            p, d = paths[idx[0]], durs[idx[0]]
        else:
            p = os.path.join(tmpdir, f"assembly_{depth}_{gi}.mp4")
            _run(rg.assembly_args([paths[i] for i in idx], [durs[i] for i in idx],
                                  [("cut", 0.0)] + [trans[i] for i in idx[1:]], p, fps=fps),
                 f"assembly part {gi + 1} (level {depth})")
            try:
                d = probe(p).duration or 0.0
            except Exception:
                d = 0.0
            if d <= 0:
                starts = rg.assembly_offsets([durs[i] for i in idx], [("cut", 0.0)] + [trans[i] for i in idx[1:]])
                d = starts[-1] + durs[idx[-1]]
        parts.append(p)
        part_durs.append(d)
        part_trans.append(("cut", 0.0) if gi == 0 else trans[idx[0]])
    return _assemble_batched(parts, part_durs, part_trans, out, fps, tmpdir, pixels, depth + 1)


def _fonts_dir() -> str | None:
    d = settings.thumbnail_fonts_dir
    return d if d and os.path.isdir(d) else None


def clip_effects(plan: CreativePlan, t: "tpl.Template | None", beat_times: list[float], transcript: list[dict]) -> list[dict]:
    """
    Per-clip render vocabulary, derived from the template and each item's
    editorial role (the plan says *what* a shot is for; this decides how it
    is finished):
      eased speed ramp   items the planner sped up (> 1x) glide back to real time
      flash + whip-zoom  the drop (role "reveal") in montage templates
      beat punch-ins     zoom bumps on the beats inside drop / post-drop shots
      impact shake       action templates, on the drop and on impact cues
    Dialogue shots never get punches, shakes or ramps.
    """
    items = plan.timeline
    out = [{} for _ in items]
    if t is None:
        return out
    montage = t.dialogue_policy == "music_first" or any(it.role == "reveal" for it in items)
    impacts = [c.time for c in plan.sound_design if c.kind in ("impact", "boom")]
    for i, it in enumerate(items):
        fx: dict = {}
        speech = any(seg["start"] < it.source_end and seg["end"] > it.source_start for seg in transcript) \
            and t.dialogue_policy != "music_first"
        if speech:
            out[i] = fx
            continue
        if it.speed > 1.01 and t.motion.speed_ramps:
            fx["ramp"] = True
        if it.category == "burst" and t.bursts:
            fx["burst"] = True
            out[i] = fx
            continue
        if (it.category == "collage" or (montage and it.role == "reveal")) and t.collage_strips >= 2:
            fx["collage"] = t.collage_strips
            out[i] = fx
            continue
        if montage and it.role == "reveal":
            fx["whip"] = True
            if "fadewhite" in t.transitions.allowed or t.impact_shake or t.transitions.intensity >= 0.35:
                fx["flash"] = True
        if montage and beat_times and plan.beat_sync.strength >= 0.6 and it.role in ("reveal", "action"):
            every = 1 if t.motion.punch_in == "dynamic" else 2
            bs = [b - it.timeline_start for b in beat_times if it.timeline_start + 0.12 < b < it.timeline_end - 0.08]
            if bs:
                fx["pulses"] = [round(b, 3) for b in bs[::every]]
                fx["pulse_amp"] = 0.07 if t.motion.punch_in == "dynamic" else 0.035
        if t.impact_shake:
            sh = [round(c - it.timeline_start, 3) for c in impacts if it.timeline_start - 0.05 <= c < it.timeline_end - 0.1]
            if it.role == "reveal" and not sh:
                sh = [0.0]
            if sh:
                fx["shakes"] = [max(0.0, x) for x in sh]
        out[i] = fx
    return out


def render_plan(inp: RenderInputs) -> dict:
    plan = inp.plan
    out = plan.output
    W, H, fps = out.width, out.height, out.fps
    items = plan.timeline
    compute_timeline_positions(items)
    shots = {s["id"]: s for s in inp.analysis.get("shots", [])}
    src_w, src_h = inp.media.display_width, inp.media.display_height
    t = tpl.resolve(plan.template_id)
    fxs = clip_effects(plan, t, inp.beat_times, inp.transcript)

    # 1. clips
    clip_paths, durations = [], []
    n = len(items)
    for i, it in enumerate(items):
        if inp.cancelled():
            raise RenderCancelled()
        inp.progress("rendering_clips", 10 + int(55 * i / max(1, n)))
        p = os.path.join(inp.tmpdir, f"clip_{i:03d}.mp4")
        focus = (shots.get(it.shot_id) or {}).get("face_center_x")
        framing = t.framing if t is not None else "auto"
        if fxs[i].get("collage") or fxs[i].get("burst"):
            from app.services.creative import amv, amv_render
            n_src = fxs[i]["collage"] if fxs[i].get("collage") else 6
            srcs = amv.pick_sources(it, inp.analysis, n_src, it.out_duration if fxs[i].get("collage") else 0.2)
            if fxs[i].get("collage"):
                bt = [b for b in inp.beat_times if it.timeline_start - 0.01 <= b < it.timeline_end]
                step = (bt[1] - bt[0]) / 2 if len(bt) > 1 else None
                args = amv_render.collage_args(inp.source_path, p, sources=srcs, dur=it.out_duration, W=W, H=H, fps=fps,
                                               src_w=src_w, src_h=src_h, framing=framing, grade=plan.visual.grade,
                                               grade_strength=plan.visual.grade_strength, step=step,
                                               fit_whole=plan.output.fit == "fit",
                                               order_seed=(sum(map(ord, it.id)) * 2654435761 + i) % 100003)
            else:
                args = amv_render.burst_args(inp.source_path, p, sources=srcs, dur=it.out_duration, W=W, H=H, fps=fps,
                                             src_w=src_w, src_h=src_h, framing=framing, grade=plan.visual.grade,
                                             grade_strength=plan.visual.grade_strength, seed=len(it.id) * 7919 + i,
                                             fit_whole=plan.output.fit == "fit")
            _run(args, f"{'collage' if fxs[i].get('collage') else 'burst'} {it.id}")
            clip_paths.append(p)
            durations.append(it.out_duration)
            continue
        args = rg.clip_args(
            inp.source_path, p, start=it.source_start, end=it.source_end, speed=it.speed, W=W, H=H, fps=fps,
            src_w=src_w, src_h=src_h, has_audio=inp.media.has_audio,
            keep_audio=plan.keep_original_audio and it.keep_original_audio,
            motion=it.motion, motion_scale=it.motion_scale, grade=plan.visual.grade,
            grade_strength=plan.visual.grade_strength, focus_x=focus,
            adjust=(it.brightness or 1.0, it.contrast or 1.0, it.saturation or 1.0)
            if any(v is not None for v in (it.brightness, it.contrast, it.saturation)) else None,
            fx=fxs[i], framing=framing, audio_gain=it.audio_gain, fit_whole=plan.output.fit == "fit",
        )
        _run(args, f"clip {it.id}")
        try:
            d = probe(p).duration
        except Exception:
            d = it.out_duration
        clip_paths.append(p)
        durations.append(d if d > 0 else it.out_duration)

    # 2. assembly
    inp.progress("assembling", 68)
    transitions = [("cut", 0.0)] + [(it.transition_in, it.transition_duration) for it in items[1:]]
    assembled = os.path.join(inp.tmpdir, "assembled.mp4")
    if all(tr == "cut" for tr, _ in transitions[1:]):
        lst = os.path.join(inp.tmpdir, "clips.txt")
        with open(lst, "w", encoding="utf-8") as fh:
            for p in clip_paths:
                fh.write("file '" + os.path.abspath(p).replace("\\", "/").replace("'", "'\\''") + "'\n")
        _run(rg.concat_copy_args(lst, assembled), "concat")
    else:
        _assemble_batched(clip_paths, durations, transitions, assembled, fps, inp.tmpdir, W * H)
    starts = rg.assembly_offsets(durations, transitions)
    for it, s, d in zip(items, starts, durations):
        it.timeline_start, it.timeline_end = round(s, 3), round(s + d, 3)
    total = items[-1].timeline_end
    if inp.cancelled():
        raise RenderCancelled()

    # 3. graphics + mix
    inp.progress("mixing_audio", 78)
    ass_path = None
    if (plan.typography.caption_style != "none" and plan.typography.burn_captions) or plan.typography.events:
        ass_path = os.path.join(inp.tmpdir, "graphics.ass")
        with open(ass_path, "w", encoding="utf-8") as fh:
            fh.write(build_ass(plan, inp.transcript, W, H))
    speech_tl = rg.speech_to_timeline(items, inp.transcript)
    end_fade = 0.8 if plan.ending.strategy in ("fade_out", "title_card") else 0.0
    sfx = [c for c in inp.sfx if 0 <= c["time"] < total - 0.05]
    grain, vig = rg.FINISH.get(plan.visual.grade, (0.0, 0.0))
    strength = max(0.0, min(1.0, plan.visual.grade_strength))
    speech_ratio = float(inp.analysis.get("speech_ratio") or 0.0)
    src_gain = 0.0
    if t is not None and t.dialogue_policy == "music_first" and inp.music_path and not t.ambient_audio and speech_ratio < 0.15:
        src_gain = -9.0   # montage with no dialogue: the score leads, camera audio sits underneath
    if t is not None and t.source_audio_db is not None:
        src_gain = t.source_audio_db
    # A speaker is never muted: the voice stays at full level during speech
    # (final_args gates it to speech ranges) and the music ducks underneath.
    if speech_tl:
        plan.keep_original_audio = True
    inp.progress("final_encode", 85)
    _run(rg.final_args(
        assembled, inp.out_path, duration=total, W=W, H=H, ass_path=ass_path, fonts_dir=_fonts_dir(),
        music_path=inp.music_path, music_offset=inp.music_offset, music_speech=speech_tl,
        music_gain_speech_db=plan.music.choice.gain_under_speech_db,
        music_gain_free_db=plan.music.choice.gain_no_speech_db,
        keep_dialogue=plan.keep_original_audio, sfx=sfx, logo_path=inp.logo_path,
        progress_bar=plan.typography.progress_bar, accent=plan.typography.accent_color,
        end_fade=end_fade, video_bitrate=inp.video_bitrate,
        letterbox=(t.letterbox if t is not None else 0.0), grain=grain * strength * 1.4,
        vignette=vig * strength, source_gain_db=src_gain,
    ), "final encode")

    # 4. validation
    inp.progress("validating", 95)
    allowed_black = []
    for it in items:
        if it.transition_in in ("fadeblack",):
            allowed_black.append((it.timeline_start - it.transition_duration, it.timeline_start + it.transition_duration))
    if end_fade:
        allowed_black.append((total - end_fade - 0.2, total + 0.1))
    report = validate_output(inp.out_path, expected_duration=total, width=W, height=H,
                             expect_audio=True, allowed_black=allowed_black)
    report.update({
        "duration": round(total, 3), "clips": n,
        "transitions": sum(1 for tr, _ in transitions[1:] if tr != "cut"),
        "beat_aligned_cuts": sum(1 for it in items if it.beat_aligned),
        "sfx": len(sfx), "music": bool(inp.music_path), "captions": bool(ass_path),
        "speed_ramps": sum(1 for f in fxs if f.get("ramp")),
        "flash_frames": sum(1 for f in fxs if f.get("flash")),
        "whip_zooms": sum(1 for f in fxs if f.get("whip")),
        "beat_punches": sum(len(f.get("pulses") or []) for f in fxs),
        "shakes": sum(len(f.get("shakes") or []) for f in fxs),
        "collages": sum(1 for f in fxs if f.get("collage")), "bursts": sum(1 for f in fxs if f.get("burst")),
        "letterbox": bool(t is not None and t.letterbox and W / max(H, 1) < t.letterbox - 0.01),
        "grain": round(grain * strength * 1.4, 2),
    })
    if not report["ok"]:
        raise RenderFailed("Output validation failed: " + "; ".join(report["errors"]))
    return report
