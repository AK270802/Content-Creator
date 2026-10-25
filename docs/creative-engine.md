# Creative editing engine

Upload → analysis → creative plan (template-driven) → review → render with music, beat sync, SFX, captions → designed thumbnails.

Code: `backend/app/services/creative/` (see module docstring in `__init__.py`). Tests: `backend/tests/test_creative_engine.py` (the end-to-end render test needs `ffmpeg` on PATH or `FFMPEG_BIN`).

## Pipeline stages (`GET /api/v1/videos/{id}/progress`)
downloading → probing → detecting_scenes → timeline_events → tagging_scenes → scene_thumbnails → proxy → extracting_audio → transcribing (word timings) → embedding → analysing → planning → music → thumbnails → ready (→ auto render if `auto_render`).

## Environment variables
| Variable | Default | Purpose |
|---|---|---|
| `PLANNING_MODEL_*`, `LLM_PROVIDER`, keys | — | AI creative director. Without it the deterministic planner is used (plans still footage-specific). |
| `FFMPEG_BIN` / `FFPROBE_BIN` | `ffmpeg` / `ffprobe` | Media tools |
| `RENDER_FPS`, `RENDER_PRESET`, `RENDER_TIMEOUT_S` | 30, veryfast, 3600 | Render engine |
| `AUTO_RENDER_DEFAULT` | false | Render right after planning |
| `DEFAULT_TEMPLATE_ID` | auto | Template when the user picks none |
| `MUSIC_LIBRARY_DIR` / `SFX_LIBRARY_DIR` | `/app/media-library/{music,sfx}` | Curated libraries (mounted from `./media-library`) |
| `JAMENDO_CLIENT_ID` | — | Jamendo catalogue search (only commercial-use CC licences are auto-selected) |
| `MUSIC_REQUIRE_COMMERCIAL` | true | Block non-commercial licences |
| `FREESOUND_API_KEY` | — | SFX search (CC0 / CC BY only) |
| `THUMBNAIL_FONTS_DIR` | /usr/share/fonts | Fonts for captions/thumbnails (Dockerfile installs DejaVu + Liberation) |
| `WHISPER_WORD_TIMESTAMPS` | true | Word-synced captions + speech-safe cuts |
| `USAGE_MONTHLY_UPLOADS`, `USAGE_MONTHLY_RENDER_MINUTES` | 0 (unlimited) | Quotas |

## Music / SFX library format
`media-library/music/library.json` (same shape for `sfx/`, use `genre` = sfx kind: whoosh, impact, riser, pop, click, boom, swell, ambience):
```json
[{"id": "drive-01", "file": "drive.mp3", "title": "Drive", "artist": "Name", "genre": "phonk",
  "moods": ["aggressive"], "energy": 0.9, "bpm": 140, "duration": 128, "instrumental": true,
  "license_name": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
  "attribution": "\"Drive\" by Name — CC BY 4.0", "commercial_use": true, "redistribution": true}]
```
Entries without `license_name` and `commercial_use` are ignored. Users can also upload their own tracks (`POST /music/tracks`, they declare the licence).

When no licensed track fits, the engine uses an **original generated rhythm bed** (labelled "Generated" in the plan and render report) and synthesised sound effects — never unlicensed audio.

## Migrations
Run `alembic upgrade head` (revision 013). The API also applies the same idempotent `ALTER TABLE … IF NOT EXISTS` statements on start-up, so an existing UAT database works without a manual migration.

## Known limitations
- No cut-away B-roll over continuing dialogue audio (selection, punch-ins and typography are used instead).
- Subject "cutout" on thumbnails is a blur/darken separation around the detected face/sharp region, not true segmentation.
- Stabilisation and frame interpolation are not implemented; slow motion only runs on ≥48 fps sources.
- Face detection needs OpenCV (installed via `opencv-python-headless`); without it, framing falls back to motion/sharpness.
