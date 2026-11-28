"""Listen Mode: prompt + lenient parser for the silent meeting assistant (views/listen_routes.py, static/js/listen.js).
Pure functions only: no controller, no model, no network."""
import json
import math
import re
from typing import Any, List

MAX_ITEMS = 5
_FENCE = re.compile(r"```(?:json|JSON)?\s*([\s\S]*?)```")


def build_analysis_prompt(transcript_window: str, checkpoint_summary: str, open_questions: List[str], topic: str = "") -> str:
    """Prompt for one analysis round. The model must answer with ONE JSON object and nothing else."""
    oq = "\n".join(f"- {q}" for q in (open_questions or [])[:10]) or "(none)"
    topic = (topic or "").strip()[:200]
    topic_line = f"MEETING TOPIC (given by the user): {topic}\n\n" if topic else ""
    return (
        "You are a silent meeting assistant. You are listening to a live discussion on behalf of the user. "
        "Use the selected repository / web knowledge to ground your answers; never invent facts.\n\n"
        f"{topic_line}"
        f"CHECKPOINT SO FAR (rolling summary):\n{(checkpoint_summary or '').strip() or '(none yet)'}\n\n"
        f"OPEN QUESTIONS ALREADY SUGGESTED (do not repeat them):\n{oq}\n\n"
        f"NEW TRANSCRIPT (most recent speech; may contain recognition errors and '[User asks]:' lines):\n{(transcript_window or '').strip()}\n\n"
        "The user may also speak or type a question or request DIRECTLY to you (for example a single short spoken prompt, or a "
        "'[User asks]:' line). ALWAYS answer every such question or request in \"responses\" (topic = the question in a few words, "
        "answer = the full answer), even when it is the only thing in the transcript; never answer it only inside the summary.\n\n"
        "HOW TO WORK: when the discussion asks about the selected repository (its code, configuration, models, files, behaviour), "
        "LOOK IT UP FIRST with the repository tools described in the system instructions (one ACTION line per reply; the app runs it and "
        "returns the result). The snippets you were given are only leads: never answer a repository question from them alone and never "
        "reply that you cannot identify something before you have searched. Prefer reading config/settings files and the code that uses them.\n\n"
        "FINAL REPLY (only once you have the evidence, or when nothing needs looking up): ONLY a JSON object (no prose, no markdown fences, "
        "no ACTION line) with exactly these keys:\n"
        '{"summary": string (updated rolling checkpoint summary, at most 120 words),\n'
        ' "questions": [{"text": string, "why": string}] (leading / clarifying questions the user should ASK the room, at most 3),\n'
        ' "responses": [{"topic": string, "answer": string}] (prepared answers to questions raised in the discussion, grounded in the repo / web),\n'
        ' "actions": [{"text": string, "owner": string}] (pending action items; owner may be empty),\n'
        ' "alert": string (an urgent thing to flag now, otherwise an empty string),\n'
        ' "on_topic": true or false (is the NEW TRANSCRIPT about the meeting topic' + (" above" if topic else " or the work-related discussion so far") + '? false for casual chatter or small talk),\n'
        ' "relevance": number from 0 to 1 (how relevant the NEW TRANSCRIPT is to ' + ("the meeting topic" if topic else "the work-related discussion so far") + '; casual chatter or small talk is low)}\n'
        "Use empty lists when there is nothing to add."
    )


def _first_object(text: str) -> str:
    """The first balanced {...} in text (string / escape aware), or ''."""
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
        start = text.find("{", start + 1)
    return ""


def _s(v: Any, limit: int) -> str:
    if v is None or isinstance(v, (dict, list)):
        return ""
    return str(v).strip()[:limit]


def _items(v: Any, keys: dict, need: str = "") -> list:
    """list of dicts -> [{key: str}] capped; plain strings are accepted as the `need` key (default the first); items without it are dropped."""
    out = []
    first = need or next(iter(keys))
    for it in (v if isinstance(v, list) else [])[:MAX_ITEMS]:
        if isinstance(it, str):
            it = {first: it}
        if not isinstance(it, dict):
            continue
        d = {k: _s(it.get(k), lim) for k, lim in keys.items()}
        if d[first]:
            out.append(d)
    return out


def _on_topic(v: Any) -> bool:
    """Only an explicit false (or the string 'false') means off-topic; invalid -> True."""
    return not (v is False or (isinstance(v, str) and v.strip().lower() == "false"))


def _relevance(v: Any) -> float:
    """0..1; invalid / NaN -> 1.0."""
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        return 1.0
    try:
        f = float(v)
    except ValueError:
        return 1.0
    return 1.0 if math.isnan(f) else max(0.0, min(1.0, f))


def parse_analysis(text: str) -> dict:
    """Model answer -> {ok, summary, questions, responses, actions, alert, on_topic, relevance}. Non-JSON answers are kept as an 'Assistant note' response."""
    raw = text or ""
    candidates = [m.group(1) for m in _FENCE.finditer(raw)] + [raw]
    for cand in candidates:
        obj_text = _first_object(cand)
        if not obj_text:
            continue
        try:
            obj = json.loads(obj_text)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        out = {
            "ok": True,
            "summary": _s(obj.get("summary"), 1200),
            "questions": _items(obj.get("questions"), {"text": 300, "why": 300}),
            "responses": _items(obj.get("responses"), {"topic": 200, "answer": 1500}, "answer"),
            "actions": _items(obj.get("actions"), {"text": 300, "owner": 80}),
            "alert": _s(obj.get("alert"), 400),
        }
        # normalized only when the model sent them (absent = the client assumes on topic, relevance 1.0); an existing test pins parse_analysis("{}") to the six legacy keys
        if "on_topic" in obj:
            out["on_topic"] = _on_topic(obj["on_topic"])
        if "relevance" in obj:
            out["relevance"] = _relevance(obj["relevance"])
        return out
    note = raw.strip()[:1500]
    return {"ok": False, "summary": "", "questions": [],
            "responses": [{"topic": "Assistant note", "answer": note}] if note else [], "actions": [], "alert": "",
            "on_topic": True, "relevance": 1.0}
