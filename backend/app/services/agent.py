"""
AI copilot command → timeline edits.

The model classifies the request:
  * "cut"    — remove time ranges (silences, intro, filler, weak parts…)
  * "revise" — change the edit itself (add B-roll, beat cuts, pace, music,
               style…). Those are handled by the creative plan revision engine,
               which builds a new plan version.
No fake fallback: if the model is unavailable the response says so and nothing
is changed (it used to cut the first 5 seconds regardless of the request).
"""
import json
import re
import uuid
from typing import TypedDict

from loguru import logger

from app.config import settings
from app.schemas.agent import CutOperation, EditPlan


class AgentState(TypedDict):
    video_id: str
    instruction: str
    transcript: list[dict]
    scenes: list[dict]
    edit_plan: dict


def _endpoint():
    from app.services.llm_provider import Endpoint, planning_endpoint

    if settings.vllm_base_url:  # self-hosted model server takes precedence
        return Endpoint(base_url=settings.vllm_base_url, api_key="not-needed", model=settings.vllm_model, provider="custom")
    return planning_endpoint()


def _json_from(text: str) -> dict:
    """Parse the model's JSON, tolerating ```json fences or prose around it."""
    text = (text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    elif not text.startswith("{"):
        brace = re.search(r"\{.*\}", text, re.S)
        text = brace.group(0) if brace else text
    return json.loads(text)


def _prompt(instruction: str, transcript: list[dict], scenes: list[dict], duration: float) -> str:
    sc = [{"n": s.get("scene_number"), "start": round(s["start_time"], 2), "end": round(s["end_time"], 2)}
          for s in scenes[:120] if s.get("end_time") is not None]
    tr = [{"start": round(t["start"], 2), "end": round(t["end"], 2), "text": (t.get("text") or "")[:160]}
          for t in transcript[:250]]
    return (
        "You are the AI assistant inside a video editor. Decide how to handle the user's request.\n\n"
        f"Request: {instruction}\n"
        f"Source video length: {duration:.1f}s\n"
        f"Scenes (source seconds): {json.dumps(sc)}\n"
        f"Transcript (source seconds): {json.dumps(tr)}\n\n"
        "Rules:\n"
        '- If the request is about REMOVING parts (silences, intro, outro, filler words, a topic, weak or slow parts, '
        'keep only the best N seconds), set "mode": "cut" and list the source time ranges to remove. Use the transcript '
        "and scene times; ranges must lie inside the video and not overlap. Return an empty list if nothing matches.\n"
        '- If the request CHANGES or ADDS to the edit (B-roll, beats/beat sync, pacing, transitions, music, captions '
        'style, hook, cinematic look, zoom effects, vertical format…), set "mode": "revise" and no operations.\n\n'
        'Respond with JSON only: {"mode": "cut"|"revise", "operations": [{"type": "cut", "start_time": number, '
        '"end_time": number, "reason": string}], "summary": string}'
    )


def run_agent(video_id: str, instruction: str, transcript: list[dict], scenes: list[dict]) -> tuple[EditPlan, bool]:
    from app.services.llm_provider import make_client

    ep = _endpoint()
    duration = max([s.get("end_time") or 0 for s in scenes] + [t.get("end") or 0 for t in transcript] + [0])
    if not ep.configured:
        return EditPlan(video_id=uuid.UUID(video_id), instruction=instruction, operations=[], mode="error",
                        summary="The AI isn't configured on the server, so nothing was changed."), False
    try:
        client = make_client(ep)
        resp = client.chat.completions.create(
            model=ep.model,
            messages=[{"role": "user", "content": _prompt(instruction, transcript, scenes, duration)}],
            temperature=0.2, max_tokens=2000,
        )
        data = _json_from(resp.choices[0].message.content or "")
    except Exception as exc:
        logger.error(f"Agent LLM call failed: {exc}")
        return EditPlan(video_id=uuid.UUID(video_id), instruction=instruction, operations=[], mode="error",
                        summary="The AI couldn't process that request right now, so nothing was changed. Try again."), False

    mode = "revise" if str(data.get("mode", "cut")).lower() == "revise" else "cut"
    ops: list[CutOperation] = []
    if mode == "cut":
        for op in data.get("operations") or []:
            try:
                a, b = float(op["start_time"]), float(op["end_time"])
            except (KeyError, TypeError, ValueError):
                continue
            a, b = max(0.0, a), min(duration or b, b)
            if b - a >= 0.1:
                ops.append(CutOperation(type="cut", start_time=round(a, 3), end_time=round(b, 3),
                                        reason=str(op.get("reason") or "")[:300]))
        ops.sort(key=lambda o: o.start_time)
    summary = str(data.get("summary") or "")[:500] or (
        "This changes the edit itself — creating a revised plan." if mode == "revise" else f"{len(ops)} cut(s) suggested.")
    return EditPlan(video_id=uuid.UUID(video_id), instruction=instruction, operations=ops,
                    summary=summary, mode=mode), True
