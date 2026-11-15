"""
Fill the self-hosted free music library.

  # files you downloaded + verified (Pixabay Music, FMA, Musopen...), with manifest.json/csv
  python -m app.cli.import_music folder /app/media-library/import

  # Internet Archive, curated collections only (Musopen): public-domain / CC0 / CC BY / CC BY-SA.
  # Don't widen --query to the open Archive: uploader-set licences there are often false.
  python -m app.cli.import_music archive --limit 50

Add --include-restricted to also import NC/ND tracks (shown as "Can't use").
"""
import argparse
import csv
import json
import os
import sys

from app.db.sync_session import sync_session
from app.services.creative import library_import as lib


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("folder", help="import a folder of audio files described by a manifest")
    f.add_argument("path")
    f.add_argument("--manifest", help="manifest.json / manifest.csv (default: found in the folder)")
    m = sub.add_parser("manifest", help="print a manifest.csv draft for the audio files in a folder")
    m.add_argument("path")
    a = sub.add_parser("archive", help="import public-domain / CC music from the Internet Archive")
    a.add_argument("--query", default=lib.ARCHIVE_DEFAULT_QUERY)
    a.add_argument("--limit", type=int, default=50, help="items to search (each may hold several tracks)")
    a.add_argument("--per-item", type=int, default=3)
    for p in (f, a):
        p.add_argument("--include-restricted", action="store_true", help="also import NC/ND tracks (never auto-used)")
    args = ap.parse_args()
    if args.cmd == "manifest":
        write_manifest_draft(args.path)
        return

    with sync_session() as s:
        if args.cmd == "folder":
            stats = lib.import_folder(s, args.path, args.manifest, include_restricted=args.include_restricted)
        else:
            stats = lib.import_archive(s, args.query, args.limit, args.per_item, include_restricted=args.include_restricted)
    print(json.dumps(stats, indent=2))


AUDIO_EXT = (".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg")
# Subfolder → licence we can fill in for you. Everything else must be filled per track.
FOLDER_LICENCE = {
    "pixabay": ("", "Pixabay Content License"),
    "musopen": ("https://creativecommons.org/publicdomain/mark/1.0/", ""),
}


def write_manifest_draft(folder: str) -> None:
    """CSV draft on stdout: one row per audio file, title from the file name,
    licence pre-filled for pixabay/ and musopen/ subfolders. Review it, fill the
    blanks (FMA tracks: copy each track's licence link), then import."""
    w = csv.writer(sys.stdout)
    w.writerow(["file", "title", "artist", "genre", "moods", "license_url", "license_name", "source_url", "attribution", "instrumental"])
    for root, _, files in os.walk(folder):
        for name in sorted(files):
            if not name.lower().endswith(AUDIO_EXT):
                continue
            rel = os.path.relpath(os.path.join(root, name), folder).replace(os.sep, "/")
            top = rel.split("/")[0].lower() if "/" in rel else ""
            lic_url, lic_name = FOLDER_LICENCE.get(top, ("", ""))
            title = os.path.splitext(name)[0].replace("_", " ").replace("-", " ").strip()
            w.writerow([rel, " ".join(title.split()).title(), "", "", "", lic_url, lic_name, "", "", ""])


if __name__ == "__main__":
    main()
