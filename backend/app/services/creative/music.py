"""
Music catalogue, licensing gate and explainable track ranking.

Providers
  local     curated library: MUSIC_LIBRARY_DIR/library.json + audio files
            (administrator-supplied, licence metadata required per track)
  user      tracks a user uploaded and declared the licence for
  jamendo   Jamendo API v3 (needs JAMENDO_CLIENT_ID). Only tracks whose
            Creative Commons licence permits commercial use are eligible when
            MUSIC_REQUIRE_COMMERCIAL is on (anything with -NC is excluded).

No scraping, no download of tracks the provider does not offer for download.
If nothing licensed fits, the caller gets status "unavailable" and may use
the clearly-labelled generated rhythm bed instead (see audio_synth).
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field, asdict
from typing import Any

from loguru import logger

from app.config import settings

MUSIC_STYLES: list[dict] = [
    {"id": "hiphop", "label": "Hip-hop", "jamendo": "hiphop"},
    {"id": "trap", "label": "Trap", "jamendo": "trap"},
    {"id": "phonk", "label": "Phonk", "jamendo": "phonk"},
    {"id": "lofi_hiphop", "label": "Lo-fi hip-hop", "jamendo": "lofi"},
    {"id": "boom_bap", "label": "Boom bap", "jamendo": "hiphop"},
    {"id": "drill", "label": "Drill-inspired instrumental", "jamendo": "drill"},
    {"id": "edm", "label": "EDM", "jamendo": "electronic"},
    {"id": "synthwave", "label": "Synthwave", "jamendo": "synthwave"},
    {"id": "retrowave", "label": "Retrowave", "jamendo": "retrowave"},
    {"id": "cinematic_orchestral", "label": "Cinematic orchestral", "jamendo": "soundtrack"},
    {"id": "epic_trailer", "label": "Epic trailer", "jamendo": "epic"},
    {"id": "ambient", "label": "Ambient", "jamendo": "ambient"},
    {"id": "dark_ambient", "label": "Dark ambient", "jamendo": "darkambient"},
    {"id": "chill_electronic", "label": "Chill electronic", "jamendo": "chillout"},
    {"id": "corporate", "label": "Corporate & motivational", "jamendo": "corporate"},
    {"id": "acoustic", "label": "Acoustic", "jamendo": "acoustic"},
    {"id": "funk", "label": "Funk", "jamendo": "funk"},
    {"id": "pop_instrumental", "label": "Pop instrumental", "jamendo": "pop"},
    {"id": "documentary", "label": "Documentary & storytelling", "jamendo": "soundtrack"},
    {"id": "minimal_tech", "label": "Minimal tech", "jamendo": "minimal"},
    {"id": "gaming_electronic", "label": "Gaming & high-energy electronic", "jamendo": "electronic"},
]
STYLE_IDS = {s["id"] for s in MUSIC_STYLES}
_JAMENDO_TAG = {s["id"]: s["jamendo"] for s in MUSIC_STYLES}
_SPEED_ENERGY = {"verylow": 0.15, "low": 0.3, "medium": 0.5, "high": 0.75, "veryhigh": 0.9}


@dataclass
class TrackCandidate:
    provider: str
    provider_track_id: str
    title: str
    license_name: str
    commercial_use: bool
    artist: str | None = None
    genre: str | None = None
    moods: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    energy: float | None = None
    bpm: float | None = None
    duration: float | None = None
    instrumental: bool | None = None
    license_url: str | None = None
    attribution: str | None = None
    attribution_required: bool = True
    redistribution: bool = False
    source_url: str | None = None
    audio_url: str | None = None
    local_path: str | None = None
    storage_key: str | None = None
    db_id: str | None = None
    beat_analysis: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)


# ── licence helpers ─────────────────────────────────────────────────────────

def cc_license_flags(url: str | None) -> dict:
    """Interpret a Creative Commons licence URL."""
    u = (url or "").lower()
    if not u:
        return {"name": "Unknown", "commercial": False, "redistribution": False, "attribution": True}
    if "publicdomain" in u or "/zero/" in u or "cc0" in u:
        return {"name": "CC0", "commercial": True, "redistribution": True, "attribution": False}
    parts = []
    for p in ("by", "nc", "sa", "nd"):
        if f"/{p}/" in u or f"/{p}-" in u or f"-{p}/" in u or f"-{p}-" in u:
            parts.append(p)
    name = "CC " + "-".join(x.upper() for x in parts) if parts else "CC"
    # ND ("no derivatives") forbids adaptations; syncing a trimmed, ducked track
    # to video is an adaptation, so ND tracks are not usable in edits.
    return {"name": name, "commercial": "nc" not in parts and "nd" not in parts, "redistribution": True,
            "attribution": "by" in parts or not parts, "no_derivatives": "nd" in parts}


def eligible(track: TrackCandidate) -> tuple[bool, str]:
    if not track.license_name or track.license_name.lower() == "unknown":
        return False, "No licence information"
    if settings.music_require_commercial and not track.commercial_use:
        return False, f"{track.license_name} does not permit commercial use"
    if "ND" in (track.license_name or "").upper().replace("-", " ").split():
        return False, f"{track.license_name} forbids adaptations (syncing music to video counts as one)"
    if not (track.local_path or track.audio_url or track.storage_key):
        return False, "Audio not retrievable"
    return True, "ok"


# ── providers ───────────────────────────────────────────────────────────────

def load_local_library(kind: str = "music") -> list[TrackCandidate]:
    base = settings.music_library_dir if kind == "music" else settings.sfx_library_dir
    manifest = os.path.join(base, "library.json")
    if not os.path.exists(manifest):
        return []
    try:
        with open(manifest, encoding="utf-8") as fh:
            entries = json.load(fh)
    except Exception as exc:
        logger.warning(f"Music library manifest unreadable ({manifest}): {exc}")
        return []
    out: list[TrackCandidate] = []
    for e in entries if isinstance(entries, list) else entries.get("tracks", []):
        path = os.path.normpath(os.path.join(base, str(e.get("file", ""))))
        if not path.startswith(os.path.normpath(base)) or not os.path.exists(path):
            logger.warning(f"Library entry skipped (missing file or outside library): {e.get('file')}")
            continue
        if not e.get("license_name") or "commercial_use" not in e:
            logger.warning(f"Library entry skipped (licence metadata required): {e.get('file')}")
            continue
        out.append(TrackCandidate(
            provider="local", provider_track_id=str(e.get("id") or e["file"]),
            title=e.get("title") or os.path.basename(path), artist=e.get("artist"),
            genre=e.get("genre"), moods=list(e.get("moods") or []), tags=list(e.get("tags") or []),
            energy=e.get("energy"), bpm=e.get("bpm"), duration=e.get("duration"),
            instrumental=e.get("instrumental"), license_name=e["license_name"],
            license_url=e.get("license_url"), attribution=e.get("attribution"),
            attribution_required=bool(e.get("attribution_required", True)),
            commercial_use=bool(e["commercial_use"]), redistribution=bool(e.get("redistribution", False)),
            source_url=e.get("source_url"), local_path=path,
        ))
    return out


def search_jamendo(genres: list[str], moods: list[str], limit: int = 25) -> list[TrackCandidate]:
    if not settings.jamendo_client_id:
        return []
    import httpx

    tags = " ".join(dict.fromkeys(_JAMENDO_TAG.get(g, g) for g in genres if g)) or "instrumental"
    params = {
        "client_id": settings.jamendo_client_id, "format": "json", "limit": limit,
        "tags": tags.split()[0], "fuzzytags": " ".join(tags.split()[1:] + moods[:3]),
        "include": "musicinfo licenses", "audioformat": "mp32", "order": "popularity_total",
        "vocalinstrumental": "instrumental",
    }
    attempts = [params]
    for g in dict.fromkeys(_JAMENDO_TAG.get(x, x) for x in genres if x):
        attempts.append({**params, "tags": g, "fuzzytags": ""})
    attempts.append({k: v for k, v in params.items() if k not in ("tags", "fuzzytags")} | {"tags": "instrumental"})
    results = []
    for p in attempts:  # narrow → broad until something comes back
        try:
            r = httpx.get("https://api.jamendo.com/v3.0/tracks/", params=p, timeout=settings.provider_timeout_s)
            r.raise_for_status()
            results = r.json().get("results", [])
        except Exception as exc:
            logger.warning(f"Jamendo search failed: {exc}")
            return []
        if results:
            break
    logger.info(f"Jamendo returned {len(results)} tracks for {genres[:3]}")
    out: list[TrackCandidate] = []
    for t in results:
        lic = cc_license_flags(t.get("license_ccurl"))
        mi = t.get("musicinfo") or {}
        mtags = mi.get("tags") or {}
        audio = t.get("audiodownload") if t.get("audiodownload_allowed") else None
        out.append(TrackCandidate(
            provider="jamendo", provider_track_id=str(t["id"]), title=t.get("name") or "Untitled",
            artist=t.get("artist_name"), genre=(mtags.get("genres") or [None])[0],
            moods=list(mtags.get("vartags") or [])[:6], tags=list(mtags.get("genres") or [])[:6],
            energy=_SPEED_ENERGY.get(str(mi.get("speed") or "").lower()), duration=t.get("duration"),
            instrumental=(mi.get("vocalinstrumental") == "instrumental") if mi.get("vocalinstrumental") else None,
            license_name=lic["name"], license_url=t.get("license_ccurl"),
            attribution=f"\"{t.get('name')}\" by {t.get('artist_name')} (Jamendo) — {lic['name']} {t.get('license_ccurl') or ''}".strip(),
            attribution_required=lic["attribution"], commercial_use=lic["commercial"],
            redistribution=lic["redistribution"], source_url=t.get("shareurl"), audio_url=audio,
        ))
    return out


# ── ranking ─────────────────────────────────────────────────────────────────

def _bpm_fit(bpm: float | None, lo: int, hi: int) -> float:
    if not bpm:
        return 0.5
    for mult in (1.0, 2.0, 0.5):  # half/double-time feel still syncs
        b = bpm * mult
        if lo <= b <= hi:
            return 1.0 if mult == 1.0 else 0.8
    dist = min(abs(bpm - lo), abs(bpm - hi))
    return max(0.0, 1.0 - dist / 40.0)


def rank_tracks(cands: list[TrackCandidate], brief: dict, ctx: dict) -> list[dict]:
    """
    Score = genre 0.30 + mood 0.20 + energy 0.20 + tempo 0.15 + length 0.10
    + vocal suitability 0.05. Ineligible tracks are listed with the reason.
    """
    genres = [g.lower() for g in brief.get("genres") or []]
    moods = {m.lower() for m in brief.get("moods") or []}
    energy = float(brief.get("energy", 0.5))
    lo, hi = (brief.get("bpm_range") or [90, 120])[:2]
    need = float(ctx.get("duration") or 60.0)
    speech = float(ctx.get("speech_ratio") or 0.0)
    pref = (ctx.get("preference") or "").lower()
    ranked = []
    for c in cands:
        ok, why = eligible(c)
        cg = {(c.genre or "").lower(), *[t.lower() for t in c.tags]}
        jam = {_JAMENDO_TAG.get(g, g) for g in genres}
        genre = 1.0 if (cg & set(genres)) else (0.7 if (cg & jam) else 0.0)
        if pref and pref in cg:
            genre = 1.0
        mood = len(moods & {m.lower() for m in c.moods}) / max(1, len(moods)) if moods else 0.5
        en = 1.0 - abs((c.energy if c.energy is not None else 0.5) - energy) if c.energy is not None else 0.5
        tempo = _bpm_fit(c.bpm, int(lo), int(hi))
        length = 1.0 if (c.duration or 0) >= need else (0.6 if (c.duration or 0) >= need * 0.6 else 0.2)
        vocal = 1.0 if (c.instrumental or brief.get("vocals_allowed")) else (0.3 if speech > 0.3 else 0.7)
        score = 0.30 * genre + 0.20 * mood + 0.20 * en + 0.15 * tempo + 0.10 * length + 0.05 * vocal
        reasons = []
        if genre >= 0.7:
            reasons.append(f"genre match ({c.genre or ', '.join(c.tags[:2])})")
        if mood > 0:
            reasons.append(f"mood overlap {mood:.0%}")
        if c.bpm:
            reasons.append(f"{c.bpm:.0f} BPM vs {lo}-{hi} target")
        if c.duration:
            reasons.append(f"{c.duration:.0f}s long (edit {need:.0f}s)")
        if c.instrumental:
            reasons.append("instrumental")
        ranked.append({
            "track": c, "eligible": ok, "ineligible_reason": None if ok else why,
            "score": round(score if ok else 0.0, 4),
            "factors": {"genre": round(genre, 2), "mood": round(mood, 2), "energy": round(en, 2),
                        "tempo": round(tempo, 2), "length": round(length, 2), "vocals": round(vocal, 2)},
            "reasons": reasons,
        })
    ranked.sort(key=lambda r: r["score"], reverse=True)
    return ranked


def fetch_audio(track: TrackCandidate, dest: str) -> str:
    """Materialise the track locally. Uses only provider-sanctioned download URLs."""
    if track.local_path and os.path.exists(track.local_path):
        shutil.copyfile(track.local_path, dest)
        return dest
    if track.storage_key:
        from app.services.storage import storage_service
        storage_service.download_to_file(track.storage_key, dest)
        return dest
    if track.audio_url:
        import httpx
        with httpx.stream("GET", track.audio_url, timeout=60, follow_redirects=True) as r:
            r.raise_for_status()
            with open(dest, "wb") as fh:
                for chunk in r.iter_bytes():
                    fh.write(chunk)
        return dest
    raise RuntimeError("Track has no retrievable audio")


def candidate_from_row(row: Any) -> TrackCandidate:
    return TrackCandidate(
        provider=row.provider, provider_track_id=row.provider_track_id, title=row.title,
        artist=row.artist, genre=row.genre, moods=list(row.moods or []), tags=list(row.tags or []),
        energy=row.energy, bpm=row.bpm, duration=row.duration_seconds, instrumental=row.instrumental,
        license_name=row.license_name, license_url=row.license_url, attribution=row.attribution,
        attribution_required=row.attribution_required, commercial_use=row.commercial_use,
        redistribution=row.redistribution, source_url=row.source_url, audio_url=row.audio_url,
        storage_key=row.storage_key, db_id=str(row.id), beat_analysis=row.beat_analysis,
    )


def upsert_candidates(session, cands: list[TrackCandidate], kind: str = "music") -> None:
    """Cache provider/library metadata in music_tracks (sync session)."""
    from app.models.collab import MusicTrack

    for c in cands:
        row = session.query(MusicTrack).filter(
            MusicTrack.provider == c.provider, MusicTrack.provider_track_id == c.provider_track_id
        ).first()
        values = dict(
            kind=kind, title=c.title, artist=c.artist, genre=c.genre, moods=c.moods, tags=c.tags,
            energy=c.energy, bpm=c.bpm or (row.bpm if row else None), duration_seconds=c.duration,
            instrumental=c.instrumental, license_name=c.license_name, license_url=c.license_url,
            attribution=c.attribution, attribution_required=c.attribution_required,
            commercial_use=c.commercial_use, redistribution=c.redistribution, source_url=c.source_url,
            audio_url=c.audio_url,
        )
        if row:
            for k, v in values.items():
                setattr(row, k, v)
            c.db_id, c.beat_analysis = str(row.id), row.beat_analysis
            c.bpm = c.bpm or row.bpm
        else:
            row = MusicTrack(provider=c.provider, provider_track_id=c.provider_track_id, **values)
            session.add(row)
            session.flush()
            c.db_id = str(row.id)
    session.commit()


def gather_candidates(session, brief: dict, user_id: str | None) -> list[TrackCandidate]:
    from app.models.collab import MusicTrack

    local = load_local_library("music")
    jam = search_jamendo(list(brief.get("genres") or []), list(brief.get("moods") or []))
    try:
        upsert_candidates(session, local + jam)
    except Exception as exc:
        logger.warning(f"Music cache update failed (continuing): {exc}")
        session.rollback()
    cands = local + jam
    # self-hosted free library (see library_import.py): audio in our own storage
    lib_rows = session.query(MusicTrack).filter(
        MusicTrack.provider == "library", MusicTrack.owner_user_id.is_(None), MusicTrack.kind == "music"
    ).all()
    cands += [candidate_from_row(r) for r in lib_rows]
    if user_id:
        rows = session.query(MusicTrack).filter(
            MusicTrack.provider == "user", MusicTrack.owner_user_id == user_id, MusicTrack.kind == "music"
        ).all()
        cands += [candidate_from_row(r) for r in rows]
    return cands


def generated_choice(brief: dict, reason: str) -> dict:
    lo, hi = (brief.get("bpm_range") or [90, 120])[:2]
    return {
        "status": "generated", "provider": "generated", "track_id": None,
        "title": "Generated rhythm bed", "artist": "REELZOY engine",
        "license_name": "Original (generated)", "commercial_use": True, "attribution": None,
        "bpm": float(round((lo + hi) / 2)), "reason": reason, "ranking": [],
    }
