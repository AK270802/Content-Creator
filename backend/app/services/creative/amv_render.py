"""
ffmpeg argv builders for the creator beat-edit vocabulary (no shell, no I/O):

  content_box      the frame the picture fills (always the whole output frame)
  collage_args     vertical-strip collage: N strips, each a different source,
                   appearing one after another on sub-beats over a base shot
                   (time-gated overlays), RGB split pulse on each strip hit,
                   white flash on the first frames
  burst_args       hyper-fast burst: 2-4-frame micro-shots from different
                   sources, white/red colour flash frames, glitch block
                   displacement and RGB split
Every clip matches clip_args' output format so assembly can concat / xfade it.
"""

from __future__ import annotations

from app.config import settings
from app.services.creative.framing import contain_size, cover_filter
from app.services.creative.render_graph import _f, grade_filter


def content_box(W: int, H: int, src_w: int, src_h: int, framing: str, fit_whole: bool = False) -> tuple[int, int]:
    """Fills the whole frame; with fit_whole (export shape ≠ project shape) the whole picture, centred."""
    if fit_whole and src_w and src_h:
        return contain_size(src_w, src_h, W, H)
    return W, H


def _fit(label: str, out: str, cw: int, ch: int, fps: int, dur: float, grade: str, gs: float) -> str:
    g = grade_filter(grade, gs)
    return (f"[{label}]setpts=PTS-STARTPTS,fps={fps},{cover_filter(cw, ch)},"
            f"tpad=stop_mode=clone:stop_duration={_f(dur)},trim=0:{_f(dur)},setpts=PTS-STARTPTS"
            + (f",{g}" if g else "") + f"[{out}]")


def _finish(last: str, W: int, H: int, cw: int, ch: int, fps: int) -> str:
    pad = f",pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black" if (cw, ch) != (W, H) else ""
    return f"[{last}]format=yuv420p{pad},fps={fps},setsar=1[v]"


def _enc(args: list[str], graph: str, n_inputs: int, dur: float, out: str) -> list[str]:
    args += ["-f", "lavfi", "-t", _f(dur), "-i", "anullsrc=r=48000:cl=stereo"]
    return args + [
        "-filter_complex", graph, "-map", "[v]", "-map", f"{n_inputs}:a",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-r", str(settings.render_fps),
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-t", _f(dur), out,
    ]


def strip_schedule(n: int, dur: float, step: float | None) -> list[float]:
    """When each strip appears: on sub-beats (step), all in by ~70% so the full collage reads before the cut."""
    step = step if step and step > 0.04 else dur * 0.7 / max(1, n - 1)
    step = min(step, dur * 0.7 / max(1, n - 1))
    return [round(k * step, 3) for k in range(n)]


def collage_args(src: str, out: str, *, sources: list[tuple[float, float]], dur: float, W: int, H: int, fps: int,
                 src_w: int, src_h: int, framing: str, grade: str, grade_strength: float,
                 step: float | None = None, order_seed: int = 0, flash: bool = True, fit_whole: bool = False) -> list[str]:
    n = len(sources)
    cw, ch = content_box(W, H, src_w, src_h, framing, fit_whole)
    sw = cw // n // 2 * 2
    args = [settings.ffmpeg_bin, "-y", "-v", "error"]
    for s, d in sources:
        args += ["-ss", _f(max(0.0, s)), "-t", _f(max(d, dur) + 0.2), "-i", src]
    parts = [_fit(f"{k}:v", f"s{k}", cw, ch, fps, dur, grade, grade_strength) for k in range(n)]
    # strip k comes from source k; positions shuffled so strips land out of order like a hand-built collage
    pos = list(range(n))
    for i in range(n - 1, 0, -1):
        j = (order_seed >> (i * 3)) % (i + 1)
        pos[i], pos[j] = pos[j], pos[i]
    times = strip_schedule(n, dur, step)
    base = "s0"
    for k in range(1, n):
        parts.append(f"[s{k}]crop={sw}:{ch}:{pos[k] * sw}:0[st{k}]")
        nxt = f"c{k}"
        parts.append(f"[{base}][st{k}]overlay=x={pos[k] * sw}:y=0:enable='gte(t,{_f(times[k])})'[{nxt}]")
        base = nxt
    # thin black gutters between strips once they are in
    gut = "".join(f",drawbox=x={k * sw - 2}:y=0:w=4:h={ch}:color=black:t=fill:enable='gte(t,{_f(times[min(k, n - 1)])})'"
                  for k in range(1, n))
    hits = "+".join(f"between(t,{_f(x)},{_f(x + 0.05)})" for x in times[1:]) or "0"
    accents = f"{gut},rgbashift=rh=-8:bh=8:enable='{hits}'"
    if flash:
        accents += f",fade=t=in:st=0:d={_f(max(3.0 / fps, 0.1))}:color=white"
    parts.append(f"[{base}]null{accents}[col]")
    parts.append(_finish("col", W, H, cw, ch, fps))
    return _enc(args, ";".join(parts), n, dur, out)


def burst_pattern(dur: float, fps: int, seed: int = 0) -> list[tuple[str, int]]:
    """('shot', frames) / ('white'|'red', frames) items filling `dur`: 2-4 frame shots, a 1-frame flash every few."""
    total = max(1, int(round(dur * fps)))
    out, k, used = [], 0, 0
    while used < total:
        if k % 4 == 3:
            item = ("red" if (seed >> k) & 1 else "white", 1)
        else:
            item = ("shot", (2, 3, 4)[(seed >> (k * 2)) % 3])
        f = min(item[1], total - used)
        out.append((item[0], f))
        used += f
        k += 1
    return out


def burst_args(src: str, out: str, *, sources: list[tuple[float, float]], dur: float, W: int, H: int, fps: int,
               src_w: int, src_h: int, framing: str, grade: str, grade_strength: float, seed: int = 0, fit_whole: bool = False) -> list[str]:
    cw, ch = content_box(W, H, src_w, src_h, framing, fit_whole)
    pattern = burst_pattern(dur, fps, seed)
    # Every source is one continuous layer; each micro-shot is a time window in
    # which that layer is shown (time-gated overlays, like the collage), flash
    # frames are full-frame colour boxes. No concat of dozens of tiny inputs.
    n = max(1, len(sources))
    args = [settings.ffmpeg_bin, "-y", "-v", "error"]
    for s, _ in sources:
        args += ["-ss", _f(max(0.0, s)), "-t", _f(dur + 0.3), "-i", src]
    parts = [_fit(f"{k}:v", f"s{k}", cw, ch, fps, dur, grade, grade_strength) for k in range(n)]
    windows: dict[int, list[tuple[float, float]]] = {}
    flashes: list[tuple[str, float, float]] = []
    t0, si = 0.0, 0
    for kind, f in pattern:
        t1 = t0 + f / fps
        if kind == "shot":
            windows.setdefault(si % n, []).append((t0, t1))
            si += 1
        else:
            flashes.append(("white" if kind == "white" else "0xD01020", t0, t1))
        t0 = t1
    gate = lambda ws: "+".join(f"gte(t,{_f(a - 0.001)})*lt(t,{_f(b - 0.001)})" for a, b in ws) or "0"
    base = "s0"
    for k in range(1, n):
        if k in windows:
            parts.append(f"[{base}][s{k}]overlay=0:0:enable='{gate(windows[k])}'[o{k}]")
            base = f"o{k}"
        else:
            parts.append(f"[s{k}]nullsink")
    fl = "".join(f",drawbox=x=0:y=0:w=iw:h=ih:color={c}:t=fill:enable='{gate([(a, b)])}'" for c, a, b in flashes)
    parts.append(f"[{base}]null{fl}[cat]")
    n_in = n
    band_y = int(ch * 0.38) // 2 * 2
    parts.append("[cat]split[g0][g1]")
    parts.append(f"[g1]crop={cw}:{max(2, ch // 6 // 2 * 2)}:0:{band_y},rgbashift=rh=-12:bh=12[band]")
    parts.append(f"[g0][band]overlay=x='if(eq(mod(n,3),0),{cw // 18},-{cw // 24})':y={band_y}:enable='lt(mod(n,4),2)',"
                 f"rgbashift=rh=5:bh=-5[gl]")
    parts.append(_finish("gl", W, H, cw, ch, fps))
    return _enc(args, ";".join(parts), n_in, dur, out)
