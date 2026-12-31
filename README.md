# Content-Creator

[![CI](https://github.com/AK270802/Content-Creator/actions/workflows/ci.yml/badge.svg)](https://github.com/AK270802/Content-Creator/actions/workflows/ci.yml)

Self-hosted pipeline that turns long footage into short edited videos.

**The design problem:** a language model can propose an edit that cannot be rendered: a shot that does not exist, a cut in the middle of a word, an effect the engine does not support. The creative engine treats model output as a proposal and checks it before anything is rendered.

## Architecture

```mermaid
flowchart LR
  U[Upload] --> S[Scene detection] --> T[Transcription and embeddings] --> A[Footage analysis] --> P[Planner] --> V{Validate and repair} --> R[Review] --> O[Render]
  V -- nothing renderable --> P
```

## Design decisions

| Decision | Why | Cost |
|---|---|---|
| Never render unvalidated model output | Bad plans fail early and visibly | Every new effect needs a validator rule |
| Deterministic planner when no model is configured | The product still works without an LLM | Less varied edits |
| One bounded replan | A failing model cannot loop or run up cost | Some jobs fail where a third try might pass |
| Only licensed or generated audio | No unlicensed music in output | Smaller music choice |

## Guardrails against model errors

- Unknown shot references are removed and every repair is reported.
- Cuts are moved off words, and unsupported motions, transitions, grades and effects are rejected.
- The older segment planner validates the response schema and retries once, but does not yet check that scene IDs exist.

## Evaluation

| Measure | Status |
|---|---|
| Automated tests | 206 pass in CI, with the large model libraries left out |
| Share of model plans needing repair | Not measured yet |
| Plan quality against a human edit | Not measured yet |
| Transcription error rate | Not measured yet |
| Render time per minute of footage | Not measured yet |

## Roadmap

- Measure the items in the evaluation table.
- Check scene IDs in the older segment planner.

## Stack

FastAPI, Celery, Redis, PostgreSQL, Qdrant, MinIO, ffmpeg, faster-whisper, LangGraph, Prometheus, Grafana

## Quick start

```bash
cp backend/.env.example .env   # change every password and secret
docker compose up --build
cd backend && python -m pytest
```

Details and known limitations: [docs/creative-engine.md](docs/creative-engine.md).
