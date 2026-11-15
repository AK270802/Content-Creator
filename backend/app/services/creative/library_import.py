"""
Self-hosted free music library.

Populates `music_tracks` with provider="library" rows whose audio lives in our
own MinIO/S3 bucket (never hotlinked — FMA and others forbid that). Every
track keeps its licence, source and an auto-generated attribution line, and
is analysed for duration, BPM and energy so the AI can rank it.

Two sources:
  * folder  — files you downloaded and checked by hand (Pixabay Music, Free
              Music Archive, Musopen, ...) plus a manifest (JSON or CSV) that
              records each file's licence and source page.
  * archive — Internet Archive search, restricted to public-domain / CC0 /
              CC BY / CC BY-SA audio, downloaded through its public API.

Licences: CC0 / public domain / CC BY / CC BY-SA → usable (attribution added
when required). NC (non-commercial) and ND (no derivatives — syncing music to
video is an adaptation) are imported only with --include-restricted and are
then shown as "Can't use" in the library. Free to listen ≠ free to use: the
importer refuses tracks without a licence.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, field

import httpx
from loguru import logger

from app.config import settings
from app.services.creative.music import cc_license_flags

PROVIDER = "library"
STORAGE_PREFIX = "music-library"
# Generic client id — no personal/contact details in requests to third parties.
_UA = {"User-Agent": "reelzoy-music-importer/1.0"}
MIN_SECONDS, MAX_SECONDS = 15.0, 15 * 60.0


@dataclass
class TrackMeta:
    title: str
    source_url: str | None = None
    artist: str | None = None
    genre: str | None = None
    moods: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    license_url: str | None = None
    license_name: str | None = None
    attribution: str | None = None
    instrumental: bool | None = None
    source_id: str | None = None  # stable id at the source (dedupe)


@dataclass
class Licence:
    name: str
    commercial: bool
    attribution_required: bool
    redistribution: bool
    restricted_reason: str | None = None  # NC / ND / unknown


def resolve_licence(url: str | None, name: str | None) -> Licence:
    """Licence from a CC URL or a known licence name."""
    n = (name or "").strip()
    low = n.lower()
    if url and "publicdomain/mark" in url.lower():
        return Licence("Public Domain", True, False, True)
    if url and "creativecommons.org" in url.lower():
        f = cc_license_flags(url)
        reason = None
        if f.get("no_derivatives"):
            reason = f"{f['name']} forbids adaptations (syncing music to video counts as one)"
        elif not f["commercial"]:
            reason = f"{f['name']} does not permit commercial use"
        return Licence(f["name"], f["commercial"], f["attribution"], f["redistribution"], reason)
    if any(k in low for k in ("public domain", "publicdomain", "cc0", "pdm")) or (url and "publicdomain" in url.lower()):
        return Licence("Public Domain" if "cc0" not in low else "CC0", True, False, True)
    if "pixabay" in low:
        # Commercial use allowed, no attribution needed; standalone redistribution is not.
        return Licence("Pixabay Content License", True, False, False)
    if low:
        # A named licence we can't interpret automatically — keep it, but don't auto-use it.
        return Licence(n[:128], False, True, False, f"'{n}' needs a manual licence review")
    return Licence("Unknown", False, True, False, "No licence information")


def attribution_line(meta: TrackMeta, lic: Licence) -> str | None:
    if meta.attribution:
        return meta.attribution
    if not lic.attribution_required:
        return None
    who = f" by {meta.artist}" if meta.artist else ""
    src = f" ({meta.source_url})" if meta.source_url else ""
    return f"Music: “{meta.title}”{who}{src}, licensed under {lic.name}."


def _sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _transcode(src: str, dst: str) -> None:
    """Normalise to 192 kbps MP3: consistent previews, smaller than WAV/FLAC."""
    res = subprocess.run(
        [settings.ffmpeg_bin, "-v", "error", "-y", "-i", src, "-vn", "-ac", "2", "-ar", "44100",
         "-c:a", "libmp3lame", "-b:a", "192k", dst],
        capture_output=True, text=True, timeout=600,
    )
    if res.returncode != 0:
        raise RuntimeError(f"transcode failed: {res.stderr[-300:]}")


def _analyse(path: str) -> dict:
    """Duration, BPM, beat grid and a 0-1 energy estimate."""
    import numpy as np
    from app.services.creative import beats

    grid = beats.detect_beats(path)
    y = beats.load_mono(path)
    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) if y.size else 0.0
    energy = round(min(1.0, max(0.05, rms / 0.25)), 3)
    return {"duration": grid.duration, "bpm": grid.bpm, "grid": grid.to_dict(), "energy": energy}


def import_file(session, path: str, meta: TrackMeta, *, include_restricted: bool = False) -> str:
    """Import one audio file. Returns 'imported' | 'duplicate' | 'skipped: <why>'."""
    from app.models.collab import MusicTrack
    from app.services.storage import storage_service

    lic = resolve_licence(meta.license_url, meta.license_name)
    if lic.name == "Unknown":
        return "skipped: no licence"
    if lic.restricted_reason and not include_restricted:
        return f"skipped: {lic.restricted_reason}"

    digest = _sha1(path)
    track_id = meta.source_id or digest
    exists = session.query(MusicTrack).filter(
        MusicTrack.provider == PROVIDER,
        (MusicTrack.provider_track_id == track_id) | (MusicTrack.tags.contains([f"sha1:{digest}"])),
    ).first()
    if exists:
        return "duplicate"

    with tempfile.TemporaryDirectory() as tmp:
        mp3 = os.path.join(tmp, "track.mp3")
        _transcode(path, mp3)
        info = _analyse(mp3)
        if not MIN_SECONDS <= info["duration"] <= MAX_SECONDS:
            return f"skipped: duration {info['duration']:.0f}s outside {MIN_SECONDS:.0f}-{MAX_SECONDS:.0f}s"
        key = f"{STORAGE_PREFIX}/{digest[:2]}/{digest}.mp3"
        storage_service.upload_file(key, mp3, content_type="audio/mpeg")

    session.add(MusicTrack(
        kind="music", provider=PROVIDER, provider_track_id=track_id[:128], owner_user_id=None,
        title=meta.title[:512], artist=(meta.artist or None) and meta.artist[:512],
        genre=(meta.genre or None) and meta.genre[:64], moods=meta.moods or None,
        tags=list(dict.fromkeys([*meta.tags, f"sha1:{digest}"]))[:40],
        energy=info["energy"], bpm=info["bpm"], duration_seconds=info["duration"],
        instrumental=meta.instrumental, license_name=lic.name, license_url=meta.license_url,
        attribution=attribution_line(meta, lic), attribution_required=lic.attribution_required,
        commercial_use=lic.commercial and not lic.restricted_reason, redistribution=lic.redistribution,
        source_url=meta.source_url, storage_key=key, beat_analysis=info["grid"],
    ))
    session.commit()
    return "imported"


# ── folder + manifest ────────────────────────────────────────────────────────

def _split(v) -> list[str]:
    if isinstance(v, list):
        return [str(x).strip() for x in v if str(x).strip()]
    return [x.strip() for x in str(v or "").replace(";", ",").split(",") if x.strip()]


def read_manifest(path: str) -> list[dict]:
    if path.lower().endswith(".csv"):
        with open(path, encoding="utf-8-sig", newline="") as fh:
            return list(csv.DictReader(fh))
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, list) else data.get("tracks", [])


def import_folder(session, folder: str, manifest: str | None = None, *, include_restricted: bool = False) -> dict:
    """
    Manifest columns/keys: file, title, artist, genre, moods, tags, license_url,
    license_name, source_url, attribution, instrumental. `file` is relative to
    the folder. Files without a manifest row are skipped (no licence = no import).
    """
    manifest = manifest or next(
        (os.path.join(folder, n) for n in ("manifest.json", "manifest.csv", "library.json") if os.path.exists(os.path.join(folder, n))),
        None,
    )
    if not manifest:
        raise FileNotFoundError("No manifest.json / manifest.csv in the folder — every track needs its licence recorded.")
    stats: dict[str, int] = {}
    root = os.path.realpath(folder)
    for row in read_manifest(manifest):
        rel = str(row.get("file") or "").strip()
        path = os.path.realpath(os.path.join(folder, rel))
        if not rel or not path.startswith(root) or not os.path.isfile(path):
            result = "skipped: missing file"
        else:
            meta = TrackMeta(
                title=(row.get("title") or os.path.splitext(os.path.basename(rel))[0]).strip(),
                artist=(row.get("artist") or "").strip() or None, genre=(row.get("genre") or "").strip() or None,
                moods=_split(row.get("moods")), tags=_split(row.get("tags")),
                license_url=(row.get("license_url") or "").strip() or None,
                license_name=(row.get("license_name") or "").strip() or None,
                source_url=(row.get("source_url") or "").strip() or None,
                attribution=(row.get("attribution") or "").strip() or None,
                instrumental=str(row.get("instrumental", "")).lower() in ("1", "true", "yes") or None,
                source_id=(row.get("id") or row.get("source_url") or "").strip() or None,
            )
            try:
                result = import_file(session, path, meta, include_restricted=include_restricted)
            except Exception as exc:
                session.rollback()
                result = f"skipped: error {exc}"[:120]
        logger.info(f"[music import] {rel}: {result}")
        key = result.split(":")[0]
        stats[key] = stats.get(key, 0) + 1
    return stats


# ── Internet Archive ─────────────────────────────────────────────────────────

# Only curated collections. On the open Archive the licence is whatever the
# uploader typed — commercial songs get re-uploaded as "public domain" — so
# general search results are NOT trustworthy (and "netlabels" mixes in spoken
# word). Musopen's public-domain classical recordings are; pass --query to use
# other collections only after reviewing them.
TRUSTED_ARCHIVE_COLLECTIONS = ("musopen",)

# Licence to assume when an item in a trusted collection has no licence field.
# Musopen's own collection holds the recordings it commissioned and released
# into the public domain (https://musopen.org) — most items just don't repeat
# that in their metadata. Items that DO state a licence keep their own.
COLLECTION_DEFAULT_LICENCE = {
    "musopen": ("https://creativecommons.org/publicdomain/mark/1.0/", "Musopen releases its recordings into the public domain"),
}

ARCHIVE_DEFAULT_QUERY = (
    "mediatype:audio AND (" + " OR ".join(f"collection:{c}" for c in TRUSTED_ARCHIVE_COLLECTIONS) + ") "
    "AND -subject:audiobook AND -subject:podcast AND -subject:spoken AND -subject:interview"
)


def _archive_items(query: str, limit: int) -> list[dict]:
    r = httpx.get(
        "https://archive.org/advancedsearch.php",
        params={"q": query, "fl[]": ["identifier", "title", "creator", "licenseurl", "subject", "collection"],
                "rows": limit * 4, "page": 1, "output": "json", "sort[]": "downloads desc"},
        headers=_UA, timeout=30,
    )
    r.raise_for_status()
    return r.json().get("response", {}).get("docs", [])


def _archive_files(identifier: str) -> list[dict]:
    r = httpx.get(f"https://archive.org/metadata/{identifier}", headers=_UA, timeout=30)
    r.raise_for_status()
    files = r.json().get("files", [])
    out = []
    for f in files:
        fmt, name = f.get("format", ""), f.get("name", "")
        if fmt not in ("VBR MP3", "MP3", "128Kbps MP3", "64Kbps MP3") or not name.lower().endswith(".mp3"):
            continue
        try:
            length = float(f.get("length") or 0)
        except ValueError:  # "3:25" style
            parts = [float(p) for p in str(f.get("length")).split(":") if p]
            length = sum(p * 60 ** i for i, p in enumerate(reversed(parts)))
        size = int(f.get("size") or 0)
        if (length and not MIN_SECONDS <= length <= MAX_SECONDS) or size > 40 * 1024 * 1024:
            continue
        out.append({**f, "_length": length})
    return out


def import_archive(session, query: str = ARCHIVE_DEFAULT_QUERY, limit: int = 50, per_item: int = 3,
                   *, include_restricted: bool = False) -> dict:
    """Search the Internet Archive and import up to `per_item` tracks from each of `limit` items."""
    stats: dict[str, int] = {}
    for doc in _archive_items(query, limit):
        ident = doc["identifier"]
        lic_url = doc.get("licenseurl")
        lic_url = lic_url[0] if isinstance(lic_url, list) else lic_url
        licence_note = None
        if not lic_url:
            cols = doc.get("collection") or []
            cols = [cols] if isinstance(cols, str) else cols
            default = next((COLLECTION_DEFAULT_LICENCE[c] for c in cols if c in COLLECTION_DEFAULT_LICENCE), None)
            if default:
                lic_url, licence_note = default
        creator = doc.get("creator")
        creator = ", ".join(creator) if isinstance(creator, list) else creator
        subjects = _split(doc.get("subject"))
        lic = resolve_licence(lic_url, None)
        if lic.name == "Unknown" or (lic.restricted_reason and not include_restricted):
            # filter on the search result's licence before downloading anything
            key = "skipped"
            stats[key] = stats.get(key, 0) + 1
            continue
        try:
            files = _archive_files(ident)[:per_item]
        except Exception as exc:
            logger.warning(f"[music import] archive {ident}: {exc}")
            continue
        for f in files:
            name = f["name"]
            meta = TrackMeta(
                title=(f.get("title") or os.path.splitext(os.path.basename(name))[0]).strip(),
                artist=f.get("creator") or f.get("artist") or creator,
                genre=(f.get("genre") or (subjects[0] if subjects else None)),
                tags=subjects[:10] + ([f"licence-note:{licence_note}"] if licence_note else []), license_url=lic_url,
                source_url=f"https://archive.org/details/{ident}",
                source_id=f"archive:{ident}/{name}",
            )
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    dst = os.path.join(tmp, "dl.mp3")
                    with httpx.stream("GET", f"https://archive.org/download/{ident}/{name}", headers=_UA,
                                      timeout=120, follow_redirects=True) as resp:
                        resp.raise_for_status()
                        with open(dst, "wb") as fh:
                            for chunk in resp.iter_bytes(1 << 16):
                                fh.write(chunk)
                    result = import_file(session, dst, meta, include_restricted=include_restricted)
            except Exception as exc:
                session.rollback()
                result = f"skipped: error {exc}"[:120]
            logger.info(f"[music import] archive {ident}/{name}: {result}")
            key = result.split(":")[0]
            stats[key] = stats.get(key, 0) + 1
    return stats
