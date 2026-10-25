"""
Sound-effect selection.

Sources, in order: the curated local SFX library (SFX_LIBRARY_DIR/library.json,
entries need a `kind` plus licence fields), Freesound (FREESOUND_API_KEY; only
CC0 / CC BY results so commercial use is allowed), then original synthesised
effects from audio_synth. Every resolved cue records where its sound came from.
"""

from __future__ import annotations

import os

from loguru import logger

from app.config import settings
from app.services.creative import audio_synth
from app.services.creative.music import load_local_library, TrackCandidate, fetch_audio

_FREESOUND_QUERY = {
    "whoosh": "whoosh transition", "impact": "cinematic impact hit", "riser": "riser build up",
    "drop": "bass drop", "pop": "pop ui", "click": "ui click", "ambience": "room tone ambience",
    "boom": "deep boom", "swell": "cinematic swell",
}


def _local_by_kind() -> dict[str, list[TrackCandidate]]:
    out: dict[str, list[TrackCandidate]] = {}
    for t in load_local_library("sfx"):
        kind = (t.genre or (t.tags[0] if t.tags else "")).lower()
        if t.commercial_use or not settings.music_require_commercial:
            out.setdefault(kind, []).append(t)
    return out


def _freesound(kind: str) -> TrackCandidate | None:
    if not settings.freesound_api_key:
        return None
    import httpx

    try:
        r = httpx.get(
            "https://freesound.org/apiv2/search/text/",
            params={
                "query": _FREESOUND_QUERY.get(kind, kind),
                "filter": 'duration:[0.05 TO 4] license:("Creative Commons 0" OR "Attribution")',
                "fields": "id,name,license,previews,username,duration,url",
                "sort": "rating_desc", "page_size": 5, "token": settings.freesound_api_key,
            },
            timeout=settings.provider_timeout_s,
        )
        r.raise_for_status()
        results = r.json().get("results", [])
    except Exception as exc:
        logger.warning(f"Freesound search failed for {kind}: {exc}")
        return None
    for s in results:
        lic = s.get("license", "")
        cc0 = "zero" in lic or "publicdomain" in lic
        preview = (s.get("previews") or {}).get("preview-hq-mp3")
        if not preview:
            continue
        return TrackCandidate(
            provider="freesound", provider_track_id=str(s["id"]), title=s.get("name") or kind,
            artist=s.get("username"), genre=kind, license_name="CC0" if cc0 else "CC BY",
            license_url=lic, attribution=None if cc0 else f"\"{s.get('name')}\" by {s.get('username')} (freesound.org) — CC BY",
            attribution_required=not cc0, commercial_use=True, redistribution=True,
            source_url=s.get("url"), audio_url=preview, duration=s.get("duration"),
        )
    return None


def resolve_cues(cues: list[dict], tmpdir: str) -> tuple[list[dict], list[dict]]:
    """
    Materialise audio for each cue. Returns (cues_with_paths, credits).
    Same kind reuses the same file; synthesised sounds need no credit.
    """
    local = _local_by_kind()
    cache: dict[str, tuple[str, dict]] = {}
    credits: list[dict] = []
    out = []
    for i, cue in enumerate(cues):
        kind = cue["kind"]
        if kind not in cache:
            path, meta = None, {}
            cand = (local.get(kind) or [None])[0] or _freesound(kind)
            if cand:
                try:
                    ext = os.path.splitext(cand.local_path or cand.audio_url or ".wav")[1].split("?")[0] or ".wav"
                    path = fetch_audio(cand, os.path.join(tmpdir, f"sfx_{kind}{ext}"))
                    meta = {"source": cand.provider, "title": cand.title, "license_name": cand.license_name,
                            "attribution": cand.attribution}
                    if cand.attribution:
                        credits.append({"kind": "sfx", "text": cand.attribution})
                except Exception as exc:
                    logger.warning(f"SFX fetch failed ({kind}): {exc}")
                    path = None
            if not path:
                path = audio_synth.write_sfx(os.path.join(tmpdir, f"sfx_{kind}_gen.wav"), kind, seed=17 + len(cache))
                meta = {"source": "generated", "title": f"Generated {kind}", "license_name": "Original (generated)"}
            cache[kind] = (path, meta)
        path, meta = cache[kind]
        out.append({**cue, "path": path, "asset": meta})
    return out, credits
