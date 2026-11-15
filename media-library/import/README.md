# Free music library — import folder

1. Download tracks you have checked (Pixabay Music, Free Music Archive, Musopen, …) into this folder.
2. Copy `manifest.example.csv` to `manifest.csv` and add one row per file. A licence is required
   (`license_url` for Creative Commons / public domain, or `license_name`, e.g. "Pixabay Content License").
3. Import (stores tracks in MinIO, analyses BPM/energy, adds attribution where required):

       docker exec editor-api python -m app.cli.import_music folder /app/media-library/import

Internet Archive — curated collections only (Musopen public-domain classical).
Uploader-set licences on the open Archive are often wrong (commercial songs tagged "public domain"),
so the default query is restricted to these collections. Spot-check imports before relying on them:

       docker exec editor-api python -m app.cli.import_music archive --limit 50

NC (non-commercial) and ND (no-derivatives) tracks are skipped unless you pass `--include-restricted`;
then they are listed as "Can't use" and never picked by the AI. Free to listen ≠ free to use.
