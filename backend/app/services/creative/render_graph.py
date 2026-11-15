"""
Pure ffmpeg argument builders for the creative render engine.

Nothing here runs a process: every function returns an argv list (never a
shell string), so it is unit-testable and immune to shell injection.

Stages
  clip_args       one timeline item → normalised clip (canvas size, fps,
                  pixel format, speed, reframe/blur-fill, motion, grade, audio)
  assembly_args   clips → one stream with per-boundary cuts / xfade transitions
  final_args      captions + graphics + music bed (ducked) + SFX + loudness →
                  delivered H.264/AAC MP4
"""

from __future__ import annotations

import math
import os

from app.config import settings

# Grade profiles: eq (brightness, contrast, saturation, gamma), colorbalance
# (shadows rgb / highlights rgb), vignette angle (0 = none). Values are the
# full-strength look; `grade_filter` scales them towards neutral.
GRADES: dict[str, dict] = {
    "natural": {"eq": (0.0, 1.03, 1.04, 1.0)},
    "clean_bright": {"eq": (0.03, 1.05, 1.10, 0.97), "cb": ((0, 0, 0.01), (0.02, 0.01, -0.01))},
    "punchy": {"eq": (0.0, 1.12, 1.18, 1.0), "sharpen": 0.6},
    "vivid_pop": {"eq": (0.01, 1.10, 1.28, 0.98), "sharpen": 0.5},
    "teal_orange": {"eq": (0.0, 1.08, 1.06, 1.0), "cb": ((-0.07, 0.0, 0.07), (0.08, 0.02, -0.08))},
    "moody_dark": {"eq": (-0.04, 1.14, 0.84, 1.06), "cb": ((-0.02, 0.0, 0.03), (0.02, 0.0, -0.02)), "vignette": 0.45},
    "warm_film": {"eq": (0.01, 0.98, 0.94, 1.0), "cb": ((0.03, 0.01, -0.03), (0.05, 0.02, -0.04)), "lift": 0.045},
    "luxury_gold": {"eq": (0.0, 1.06, 0.95, 1.0), "cb": ((-0.01, -0.01, 0.02), (0.07, 0.04, -0.07)), "vignette": 0.35},
    "cool_tech": {"eq": (0.0, 1.08, 0.94, 1.0), "cb": ((-0.02, 0.0, 0.06), (-0.03, 0.01, 0.05))},
    "soft_pastel": {"eq": (0.03, 0.93, 0.90, 0.97), "lift": 0.06},
    "desat_doc": {"eq": (0.0, 1.05, 0.76, 1.0), "lift": 0.03},
    "high_contrast": {"eq": (0.0, 1.22, 1.05, 1.0), "sharpen": 0.4},
}


# Finishing per grade, applied once on the assembled edit: film grain strength
# (ffmpeg `noise` alls) and an extra vignette angle for grades without one.
FINISH: dict[str, tuple[float, float]] = {
    "natural": (0, 0), "clean_bright": (0, 0), "punchy": (3, 0.25), "vivid_pop": (0, 0.2),
    "teal_orange": (5, 0.35), "moody_dark": (8, 0), "warm_film": (10, 0.3), "luxury_gold": (5, 0),
    "cool_tech": (4, 0.3), "soft_pastel": (4, 0), "desat_doc": (7, 0.3), "high_contrast": (6, 0.35),
}


def _f(x: float) -> str:
    return f"{x:.4f}".rstrip("0").rstrip(".") or "0"


def filter_path(p: str) -> str:
    """
    Quote a filesystem path for use as a filter option value inside
    -filter_complex: single-quoted (protects , ; [ ]) with ':' escaped
    (needed for Windows drive letters). Works for POSIX paths unchanged.
    """
    p = os.path.abspath(p).replace("\\", "/")
    p = p.replace(":", "\\:").replace("'", "'\\''")
    return f"'{p}'"


def grade_filter(profile: str, strength: float) -> str:
    g = GRADES.get(profile, GRADES["natural"])
    s = max(0.0, min(1.0, strength))
    parts = []
    b, c, sat, gam = g["eq"]
    parts.append(f"eq=brightness={_f(b * s)}:contrast={_f(1 + (c - 1) * s)}:saturation={_f(1 + (sat - 1) * s)}:gamma={_f(1 + (gam - 1) * s)}")
    if "cb" in g:
        (rs, gs, bs), (rh, gh, bh) = g["cb"]
        parts.append(f"colorbalance=rs={_f(rs * s)}:gs={_f(gs * s)}:bs={_f(bs * s)}:rh={_f(rh * s)}:gh={_f(gh * s)}:bh={_f(bh * s)}")
    if g.get("lift"):
        lift = g["lift"] * s
        parts.append(f"curves=all='0/{_f(lift)} 1/{_f(1 - lift / 2)}'")
    if g.get("sharpen"):
        parts.append(f"unsharp=5:5:{_f(g['sharpen'] * s)}:5:5:0")
    if g.get("vignette"):
        parts.append(f"vignette=angle={_f(g['vignette'] * s)}")
    return ",".join(parts)


def fit_mode(src_w: int, src_h: int, dst_w: int, dst_h: int, focus_x: float | None) -> str:
    """'cover' crops to fill; 'blur_fill' keeps the whole frame over a blurred copy."""
    if not src_w or not src_h:
        return "cover"
    r = (src_w / src_h) / (dst_w / dst_h)
    # Default = the WHOLE picture, as large as fits (blurred fill around it).
    # Only crop when the shapes are practically identical (a sliver, not content).
    # Cropping on purpose is the editor's "Crop to fill" option (fill=True).
    if 0.97 <= r <= 1.03:
        return "cover"
    return "blur_fill"


def atempo_chain(speed: float) -> list[str]:
    out = []
    s = speed
    while s > 2.0:
        out.append("atempo=2.0")
        s /= 2.0
    while s < 0.5:
        out.append("atempo=0.5")
        s /= 0.5
    if abs(s - 1.0) > 1e-3:
        out.append(f"atempo={_f(s)}")
    return out


def motion_filter(motion: str, scale: float, out_dur: float, W: int, H: int, fps: int, focus_x: float) -> str:
    if motion in ("none", None) or scale <= 1.0001 and motion in ("punch_in", "punch_out"):
        return ""
    fx = min(max(focus_x, 0.0), 1.0)
    if motion == "punch_in":
        cw, ch = f"iw/{_f(scale)}", f"ih/{_f(scale)}"
        return f"crop={cw}:{ch}:(iw-{cw})*{_f(fx)}:(ih-{ch})/2,scale={W}:{H}:flags=lanczos"
    n = max(1, int(round(out_dur * fps)))
    s = max(scale, 1.03)
    up = f"scale={int(W * 1.5) // 2 * 2}:{int(H * 1.5) // 2 * 2}:flags=lanczos"
    cx = f"(iw-iw/zoom)*{_f(fx)}"
    cy = "(ih-ih/zoom)/2"
    if motion in ("push_in", "punch_out"):
        z = f"1+{_f(s - 1)}*on/{n}" if motion == "push_in" else f"{_f(s)}-{_f(s - 1)}*on/{n}"
        return f"{up},zoompan=z='{z}':x='{cx}':y='{cy}':d=1:s={W}x{H}:fps={fps}"
    if motion == "pull_out":
        z = f"{_f(s)}-{_f(s - 1)}*on/{n}"
        return f"{up},zoompan=z='{z}':x='{cx}':y='{cy}':d=1:s={W}x{H}:fps={fps}"
    if motion in ("pan_left", "pan_right"):
        frac = f"on/{n}" if motion == "pan_right" else f"(1-on/{n})"
        return f"{up},zoompan=z='{_f(s)}':x='(iw-iw/zoom)*{frac}':y='{cy}':d=1:s={W}x{H}:fps={fps}"
    return ""


def ramp_setpts(src_dur: float, speed: float, end_speed: float = 1.0) -> str | None:
    """
    Eased speed ramp: playback speed glides from fast to `end_speed` across the
    clip while the clip's length stays src_dur/speed. Output time is the
    quadratic g(x) = a*x + (1-a)*x^2 of the source position x in [0,1], whose
    slope (1/speed) rises linearly - a smooth ease-out, no visible step.
    """
    if speed <= 1.01 or end_speed >= speed:
        return None
    a = 2.0 - speed / end_speed if end_speed > 0 else 0.0   # start speed = speed / a
    a = min(max(a, 0.2), 0.99)
    out_dur = src_dur / speed
    x = f"((PTS-STARTPTS)*TB/{_f(src_dur)})"
    return f"setpts='{_f(out_dur)}*({_f(a)}*{x}+{_f(1 - a)}*{x}*{x})/TB'"


def fx_zoompan(base_z: str, fx: float, W: int, H: int, fps: int, *, whip: bool = False,
               pulses: list[float] | None = None, pulse_amp: float = 0.06,
               shakes: list[float] | None = None, shake_amp: float = 0.012) -> str:
    """
    One zoompan carrying the per-clip camera vocabulary on top of the base move:
    whip-zoom in (zooms from 1.3 to the base in ~0.2s), beat punch-ins (instant
    zoom bump that decays over ~0.18s on each beat) and a decaying shake on
    impacts. Times are clip-relative seconds; all expressions are frame based.
    """
    up = f"scale={int(W * 1.5) // 2 * 2}:{int(H * 1.5) // 2 * 2}:flags=lanczos"
    z = [base_z]
    if whip:
        wf = max(2, round(0.22 * fps))
        z.append(f"0.3*max(0,1-on/{wf})*max(0,1-on/{wf})")
    k = max(2, round(0.18 * fps))
    for p in (pulses or [])[:10]:
        f = round(p * fps)
        z.append(f"{_f(pulse_amp)}*gte(on,{f})*max(0,1-(on-{f})/{k})")
    sx, sy = [], []
    ks = max(3, round(0.3 * fps))
    for p in (shakes or [])[:4]:
        f = round(p * fps)
        env = f"gte(on,{f})*max(0,1-(on-{f})/{ks})"
        sx.append(f"{_f(shake_amp)}*iw*sin(on*2.3)*{env}")
        sy.append(f"{_f(shake_amp * 0.8)}*ih*cos(on*3.1)*{env}")
    if shakes:
        z.append("0.04")  # headroom so the shake never shows an edge
    zexpr = "+".join(z)
    x = f"clip((iw-iw/zoom)*{_f(fx)}" + ("+" + "+".join(sx) if sx else "") + ",0,iw-iw/zoom)"
    y = "clip((ih-ih/zoom)/2" + ("+" + "+".join(sy) if sy else "") + ",0,ih-ih/zoom)"
    return f"{up},zoompan=z='{zexpr}':x='{x}':y='{y}':d=1:s={W}x{H}:fps={fps}"


def _base_zoom(motion: str, scale: float, n: int) -> str | None:
    s = max(scale, 1.0)
    if motion in ("none", None, ""):
        return "1"
    if motion == "punch_in":
        return _f(s)
    if motion == "push_in":
        return f"1+{_f(max(s, 1.03) - 1)}*on/{n}"
    if motion in ("pull_out", "punch_out"):
        return f"{_f(max(s, 1.03))}-{_f(max(s, 1.03) - 1)}*on/{n}"
    return None  # pans keep their own zoompan


def clip_args(
    src: str, out: str, *, start: float, end: float, speed: float, W: int, H: int, fps: int,
    src_w: int, src_h: int, has_audio: bool, keep_audio: bool, motion: str, motion_scale: float,
    grade: str, grade_strength: float, focus_x: float | None,
    adjust: tuple[float, float, float] | None = None, fx: dict | None = None, framing: str = "auto",
    audio_gain: float | None = None, fill: bool = False,
) -> list[str]:
    """
    fx (all optional): ramp (bool, eased fast->real-time ramp for speed > 1),
    whip (bool), flash (bool, white flash frame on the first frames),
    pulses / shakes (clip-relative seconds), hblur (bool, light motion blur
    for very fast cuts).
    """
    fx = fx or {}
    src_dur = max(0.05, end - start)
    out_dur = src_dur / max(speed, 0.05)
    fxx = 0.5 if focus_x is None else focus_x
    mode = "cover" if fill else fit_mode(src_w, src_h, W, H, focus_x)
    OW, OH = W, H
    if framing == "letterbox_portrait" and not fill and src_w and src_h and src_w > src_h and H > W:
        # whole landscape picture centred on black: motion works on the picture, pad comes last
        H = int(round(W * src_h / src_w)) // 2 * 2
        mode = "cover"
    ramp = ramp_setpts(src_dur, speed) if fx.get("ramp") else None
    pre = f"[0:v]{ramp or f'setpts=(PTS-STARTPTS)/{_f(speed)}'},fps={fps}"
    if mode == "cover":
        fit = (f"{pre},scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,"
               f"crop={W}:{H}:'min(max(iw*{_f(fxx)}-{W}/2,0),iw-{W})':'(ih-{H})/2'[fit]")
    else:
        fit = (f"{pre},split=2[bgi][fgi];"
               f"[bgi]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},boxblur=24:3,eq=brightness=-0.07:saturation=0.9[bg];"
               f"[fgi]scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos[fg];"
               f"[bg][fg]overlay=(W-w)/2:(H-h)/2[fit]")
    chain = []
    n = max(1, int(round(out_dur * fps)))
    base_z = _base_zoom(motion, motion_scale, n)
    if base_z is not None and (fx.get("whip") or fx.get("pulses") or fx.get("shakes")):
        mf = fx_zoompan(base_z, fxx, W, H, fps, whip=bool(fx.get("whip")), pulses=fx.get("pulses"),
                        pulse_amp=float(fx.get("pulse_amp", 0.06)), shakes=fx.get("shakes"))
    else:
        mf = motion_filter(motion, motion_scale, out_dur, W, H, fps, fxx)
    if mf:
        chain.append(mf)
    if fx.get("hblur"):
        chain.append("tmix=frames=2")
    gf = grade_filter(grade, grade_strength)
    if gf:
        chain.append(gf)
    if adjust and any(abs(v - 1.0) > 1e-3 for v in adjust):
        b, c, s = adjust
        chain.append(f"eq=brightness={_f(max(-1.0, min(1.0, b - 1.0)))}:contrast={_f(c)}:saturation={_f(s)}")
    if fx.get("flash"):
        chain.append(f"fade=t=in:st=0:d={_f(max(3.0 / fps, 0.1))}:color=white")
    if (OW, OH) != (W, H):
        chain.append(f"pad={OW}:{OH}:0:{(OH - H) // 2}:black")
        W, H = OW, OH
    chain += [f"fps={fps}", "format=yuv420p", "setsar=1"]
    graph = fit + ";[fit]" + ",".join(chain) + "[v]"
    args = [settings.ffmpeg_bin, "-y", "-v", "error", "-ss", _f(start), "-t", _f(src_dur), "-i", src]
    if has_audio:
        af = ["asetpts=PTS-STARTPTS", *atempo_chain(speed), "aresample=48000",
              "aformat=sample_fmts=fltp:channel_layouts=stereo"]
        if not keep_audio:
            af.append("volume=0")
        elif audio_gain is not None and abs(audio_gain - 1.0) > 1e-3:
            af.append(f"volume={_f(max(0.0, min(2.0, audio_gain)))}")
        graph += ";[0:a]" + ",".join(af) + "[a]"
        amap = "[a]"
    else:
        args += ["-f", "lavfi", "-t", _f(out_dur), "-i", "anullsrc=r=48000:cl=stereo"]
        amap = "1:a"
    args += [
        "-filter_complex", graph, "-map", "[v]", "-map", amap,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-r", str(fps),
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-t", _f(out_dur), out,
    ]
    return args


def assembly_offsets(durations: list[float], transitions: list[tuple[str, float]]) -> list[float]:
    """Timeline start of each clip given (transition, duration) into it."""
    starts, acc = [], 0.0
    for i, d in enumerate(durations):
        tr, td = transitions[i] if i < len(transitions) else ("cut", 0.0)
        if i == 0 or tr == "cut":
            starts.append(acc)
            acc += d
        else:
            starts.append(acc - td)
            acc += d - td
    return [round(s, 4) for s in starts]


def assembly_args(clips: list[str], durations: list[float], transitions: list[tuple[str, float]], out: str,
                  fps: int = 30) -> list[str]:
    """
    transitions[i] is the transition INTO clip i (index 0 ignored).
    Uses xfade/acrossfade for transitions and concat for cuts.
    """
    args = [settings.ffmpeg_bin, "-y", "-v", "error"]
    for c in clips:
        args += ["-i", c]
    parts = []
    for i in range(len(clips)):
        parts.append(f"[{i}:v]settb=AVTB,setpts=PTS-STARTPTS,fps={fps}[v{i}]")
        parts.append(f"[{i}:a]asetpts=PTS-STARTPTS[a{i}]")
    cv, ca = "v0", "a0"
    acc = durations[0]
    for i in range(1, len(clips)):
        tr, td = transitions[i]
        nv, na = f"vx{i}", f"ax{i}"
        if tr == "cut" or td <= 0:
            # concat leaves the frame rate unset; xfade requires it, so restate it
            parts.append(f"[{cv}][v{i}]concat=n=2:v=1:a=0,fps={fps}[{nv}]")
            parts.append(f"[{ca}][a{i}]concat=n=2:v=0:a=1[{na}]")
            acc += durations[i]
        else:
            td = min(td, durations[i - 1] * 0.45, durations[i] * 0.45)
            off = max(0.0, acc - td)
            parts.append(f"[{cv}][v{i}]xfade=transition={tr}:duration={_f(td)}:offset={_f(off)}[{nv}]")
            parts.append(f"[{ca}][a{i}]acrossfade=d={_f(td)}:c1=tri:c2=tri[{na}]")
            acc += durations[i] - td
        cv, ca = nv, na
    args += [
        "-filter_complex", ";".join(parts), "-map", f"[{cv}]", "-map", f"[{ca}]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", out,
    ]
    return args


def concat_copy_args(list_file: str, out: str) -> list[str]:
    return [settings.ffmpeg_bin, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", list_file, "-c", "copy", out]


def duck_volume_expr(speech: list[list[float]], g_speech_db: float, g_free_db: float,
                     attack: float = 0.25, release: float = 0.4, max_terms: int = 120) -> str:
    """volume expression (dB→linear) that dips the music under dialogue with soft ramps."""
    if not speech:
        return f"{_f(10 ** (g_free_db / 20))}"
    rs = speech[:max_terms]
    terms = [
        f"clip((t-({_f(a - attack)}))/{_f(attack)},0,1)*clip((({_f(b + release)})-t)/{_f(release)},0,1)"
        for a, b in rs
    ]
    duck = f"min(1,{'+'.join(terms)})"
    return f"pow(10,({_f(g_free_db)}+({_f(g_speech_db - g_free_db)})*{duck})/20)"


def final_args(
    assembled: str, out: str, *, duration: float, W: int, H: int,
    ass_path: str | None, fonts_dir: str | None,
    music_path: str | None, music_offset: float, music_speech: list[list[float]],
    music_gain_speech_db: float, music_gain_free_db: float, keep_dialogue: bool,
    sfx: list[dict], logo_path: str | None, progress_bar: bool, accent: str,
    end_fade: float, video_bitrate: str | None = None, loudness_i: float = -14.0,
    letterbox: float = 0.0, grain: float = 0.0, vignette: float = 0.0, source_gain_db: float = 0.0,
) -> list[str]:
    args = [settings.ffmpeg_bin, "-y", "-v", "error", "-i", assembled]
    idx = 1
    music_idx = sfx_start = logo_idx = None
    if music_path:
        args += ["-ss", _f(music_offset), "-stream_loop", "-1", "-i", music_path]
        music_idx = idx
        idx += 1
    sfx_start = idx
    for s in sfx:
        args += ["-i", s["path"]]
        idx += 1
    if logo_path:
        args += ["-i", logo_path]
        logo_idx = idx
        idx += 1

    v = ["[0:v]setpts=PTS-STARTPTS"]
    if vignette > 0:
        v.append(f"vignette=angle={_f(vignette)}")
    if grain > 0:
        v.append(f"noise=alls={int(round(grain))}:allf=t")
    if letterbox and W / max(H, 1) < letterbox - 0.01:
        bar = int(round((H - W / letterbox) / 2))
        if bar >= 2:
            v.append(f"drawbox=x=0:y=0:w=iw:h={bar}:color=black:t=fill,drawbox=x=0:y=ih-{bar}:w=iw:h={bar}:color=black:t=fill")
    if ass_path:
        fd = f":fontsdir={filter_path(fonts_dir)}" if fonts_dir and os.path.isdir(fonts_dir) else ""
        v.append(f"ass=filename={filter_path(ass_path)}{fd}")
    if progress_bar:
        col = accent.lstrip("#")
        v.append(f"drawbox=x=0:y=ih-{max(6, H // 160)}:w='iw*t/{_f(max(duration, 0.1))}':h={max(6, H // 160)}:color=0x{col}@0.9:t=fill")
    if end_fade > 0:
        v.append(f"fade=t=out:st={_f(max(0.0, duration - end_fade))}:d={_f(end_fade)}")
    graph = [",".join(v) + "[vbase]"]
    if logo_idx is not None:
        lw = int(W * 0.12) // 2 * 2
        graph.append(f"[{logo_idx}:v]scale={lw}:-1,format=rgba,colorchannelmixer=aa=0.85[logo]")
        graph.append(f"[vbase][logo]overlay=W-w-{int(W * 0.03)}:{int(H * 0.03)}[vpre]")
        vlabel = "vpre"
    else:
        vlabel = "vbase"
    graph.append(f"[{vlabel}]format=yuv420p[vout]")

    mix_in = []
    if keep_dialogue and source_gain_db < -0.5 and music_speech:
        # voice-over: camera audio at full level while someone speaks, template level elsewhere
        dlg_vol = f"'{duck_volume_expr(music_speech, 0.0, source_gain_db, attack=0.12, release=0.25)}':eval=frame"
    else:
        dlg_vol = _f(10 ** (source_gain_db / 20)) if keep_dialogue else "0"
    graph.append(f"[0:a]volume={dlg_vol},aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[dlg]")
    mix_in.append("[dlg]")
    if music_idx is not None:
        expr = duck_volume_expr(music_speech if keep_dialogue else [], music_gain_speech_db, music_gain_free_db)
        graph.append(
            f"[{music_idx}:a]atrim=0:{_f(duration)},asetpts=PTS-STARTPTS,aresample=48000,"
            f"aformat=sample_fmts=fltp:channel_layouts=stereo,volume='{expr}':eval=frame,"
            f"afade=t=in:st=0:d=0.6,afade=t=out:st={_f(max(0.0, duration - 1.8))}:d=1.8[mus]"
        )
        mix_in.append("[mus]")
    for k, s in enumerate(sfx):
        ms = int(max(0.0, s["time"]) * 1000)
        graph.append(
            f"[{sfx_start + k}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"adelay={ms}|{ms},volume={_f(s.get('gain_db', -14.0))}dB[sfx{k}]"
        )
        mix_in.append(f"[sfx{k}]")
    if len(mix_in) > 1:
        graph.append(f"{''.join(mix_in)}amix=inputs={len(mix_in)}:duration=first:dropout_transition=0:normalize=0[mixed]")
        alabel = "mixed"
    else:
        alabel = "dlg"
    graph.append(f"[{alabel}]loudnorm=I={_f(loudness_i)}:TP=-1.5:LRA=11,alimiter=limit=0.94,aresample=48000[aout]")

    args += ["-filter_complex", ";".join(graph), "-map", "[vout]", "-map", "[aout]",
             "-c:v", "libx264", "-preset", settings.render_preset or "medium", "-profile:v", "high", "-pix_fmt", "yuv420p"]
    if video_bitrate:
        args += ["-b:v", video_bitrate, "-maxrate", video_bitrate, "-bufsize", video_bitrate]
    else:
        args += ["-crf", "20"]
    args += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart",
             "-t", _f(duration), out]
    return args


def speech_to_timeline(items: list, transcript: list[dict], gap: float = 0.6) -> list[list[float]]:
    """Dialogue ranges in timeline time (for music ducking)."""
    out: list[list[float]] = []
    for it in items:
        for seg in transcript:
            a, b = max(seg["start"], it.source_start), min(seg["end"], it.source_end)
            if b - a <= 0.05 or not it.keep_original_audio:
                continue
            ta = it.timeline_start + (a - it.source_start) / it.speed
            tb = it.timeline_start + (b - it.source_start) / it.speed
            if out and ta - out[-1][1] < gap:
                out[-1][1] = max(out[-1][1], tb)
            else:
                out.append([round(ta, 3), round(tb, 3)])
    return out


def clamp_finite(x: float, default: float = 0.0) -> float:
    return x if isinstance(x, (int, float)) and math.isfinite(x) else default
