"""
Creative editing engine.

  templates        24+ structured editing presets that drive every stage
  media_probe      ffprobe metadata (fps, rotation, VFR, audio) for any input
  analysis         per-shot signals, audio envelope, speech map, hook candidates
  plan_schema      versioned creative plan (validated before rendering)
  planner          LLM creative director + deterministic planner fallback
  validator        bounded validation / repair of any plan
  beats            BPM / beat grid / sections + beat-aligned cut snapping
  music            licensed-music providers, explainable ranking
  sfx              sound-effect cue selection
  render_graph     pure ffmpeg argument builders (clips, transitions, mix)
  captions_ass     template typography → ASS subtitles (word emphasis, titles)
  engine           executes a validated plan into a finished MP4
  output_validation ffprobe-based checks of the rendered file
  thumbnail_designer composited, text-rendered thumbnail concepts
"""
