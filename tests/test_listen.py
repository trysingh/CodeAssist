"""Listen Mode: analysis prompt, lenient JSON parser and the routes (/listen page, POST /api/v1/listen/analyze) with a fake controller.
The router is mounted alone on a fresh app; nothing heavy is imported."""
import asyncio
import json

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from services.listen import build_analysis_prompt, parse_analysis
from views import listen_routes

GOOD = {"summary": "We discussed the launch.", "questions": [{"text": "Who owns QA?", "why": "no owner"}],
        "responses": [{"topic": "Auth", "answer": "It uses JWT."}], "actions": [{"text": "Send the doc", "owner": "Ann"}], "alert": ""}


# ------------------------------------------------------------------ parse_analysis
def test_parse_plain_json():
    r = parse_analysis(json.dumps(GOOD))
    assert r["ok"] is True and r["summary"] == GOOD["summary"] and r["questions"] == GOOD["questions"] and r["alert"] == ""
    assert r["actions"] == GOOD["actions"] and r["responses"] == GOOD["responses"]


def test_parse_fenced_json():
    r = parse_analysis("```json\n" + json.dumps(GOOD) + "\n```")
    assert r["ok"] and r["questions"][0]["text"] == "Who owns QA?"


def test_parse_prose_around_json_with_braces_in_strings():
    obj = dict(GOOD, summary="Use {braces} and \"quotes\" } here")
    r = parse_analysis("Sure! Here you go:\n" + json.dumps(obj) + "\nHope that helps {bye}")
    assert r["ok"] and r["summary"] == obj["summary"]


def test_parse_invalid_falls_back_to_a_note():
    r = parse_analysis("I could not format this as JSON, sorry.")
    assert r["ok"] is False and r["summary"] == "" and r["questions"] == [] and r["actions"] == [] and r["alert"] == ""
    assert r["responses"] == [{"topic": "Assistant note", "answer": "I could not format this as JSON, sorry."}]
    assert parse_analysis("{broken json")["ok"] is False
    assert parse_analysis("   ")["responses"] == []
    assert parse_analysis("")["ok"] is False


def test_parse_fallback_truncates_raw_text():
    assert len(parse_analysis("x" * 5000)["responses"][0]["answer"]) == 1500


def test_parse_caps_and_truncates():
    big = {"summary": "s" * 5000, "questions": [{"text": f"q{i}", "why": "w" * 900} for i in range(9)],
           "responses": [{"topic": "t", "answer": "a" * 9000}] * 8, "actions": [{"text": f"a{i}"} for i in range(7)], "alert": "!" * 2000}
    r = parse_analysis(json.dumps(big))
    assert r["ok"] and len(r["questions"]) == 5 and len(r["responses"]) == 5 and len(r["actions"]) == 5
    assert len(r["summary"]) <= 1200 and len(r["questions"][0]["why"]) <= 300 and len(r["responses"][0]["answer"]) <= 1500 and len(r["alert"]) <= 400
    assert r["actions"][0]["owner"] == ""


def test_parse_missing_and_wrong_typed_fields():
    r = parse_analysis('{"summary": 5, "questions": "nope", "responses": [null, 3, {"topic": "x"}], "actions": ["Plain string action"]}')
    assert r["ok"] and r["summary"] == "5" and r["questions"] == [] and r["responses"] == []
    assert r["actions"] == [{"text": "Plain string action", "owner": ""}] and r["alert"] == ""
    assert parse_analysis("{}") == {"ok": True, "summary": "", "questions": [], "responses": [], "actions": [], "alert": ""}


# ------------------------------------------------------------------ prompt
def test_prompt_contains_inputs_and_json_instruction():
    p = build_analysis_prompt("Alice: when do we ship?", "Earlier we agreed on Friday.", ["Who owns QA?"])
    assert "Alice: when do we ship?" in p and "Earlier we agreed on Friday." in p and "Who owns QA?" in p
    for key in ("ONLY a JSON object", '"summary"', '"questions"', '"responses"', '"actions"', '"alert"', "120 words", "at most 3"):
        assert key in p
    assert "(none yet)" in build_analysis_prompt("x", "", []) and "(none)" in build_analysis_prompt("x", "", [])


# ------------------------------------------------------------------ routes
class FakeDb:
    def __init__(self):
        self.calls = []

    async def init_db(self):
        self.calls.append(("init",))

    async def create_thread(self, thread_id, repo_id, title):
        self.calls.append(("thread", thread_id, repo_id))

    async def save_chat_message(self, thread_id, role, text):
        self.calls.append(("msg", thread_id, role, text))


class FakeController:
    def __init__(self, answer=None, exc=None):
        self.db, self.answer, self.exc, self.seen = FakeDb(), answer if answer is not None else json.dumps(GOOD), exc, []

    async def chat_with_repo(self, repo_id, thread_id, query, **kw):
        self.seen.append((repo_id, thread_id, query, kw))
        if self.exc:
            raise self.exc
        return self.answer


def fake_choice(runner, token_mode):
    if runner == "bogus":
        raise HTTPException(status_code=400, detail="Unknown runner 'bogus'")
    return runner or "ollama", token_mode or "normal"


@pytest.fixture
def make_client():
    def make(ctl):
        listen_routes.bind(ctl, fake_choice)
        app = FastAPI()
        app.include_router(listen_routes.router)
        return TestClient(app)
    yield make
    listen_routes.get_controller = listen_routes.chat_choice = None


BODY = {"repo_id": "__general__", "session_id": "s1abc", "transcript": "Bob: should we ship Friday?", "checkpoint": "prev", "open_questions": ["q"]}


def test_analyze_ok_shape_and_persistence(make_client):
    ctl = FakeController()
    r = make_client(ctl).post("/api/v1/listen/analyze", json=BODY)
    assert r.status_code == 200
    d = r.json()
    assert d["session_id"] == "s1abc" and d["thread_id"] == "listen_s1abc" and d["request_id"]
    assert d["analysis"]["ok"] and d["analysis"]["questions"][0]["text"] == "Who owns QA?"
    repo_id, thread_id, query, kw = ctl.seen[0]
    assert (repo_id, thread_id) == ("__general__", "listen_s1abc") and "Bob: should we ship Friday?" in query and "prev" in query
    assert kw["runner"] == "ollama" and kw["web"] == "auto"
    msgs = [c for c in ctl.db.calls if c[0] == "msg"]
    assert msgs[0][2:] == ("user", "Bob: should we ship Friday?") and msgs[1][2] == "assistant" and ("thread", "listen_s1abc", "__general__") in ctl.db.calls


def test_analyze_non_json_answer_is_still_shown(make_client):
    r = make_client(FakeController(answer="just prose")).post("/api/v1/listen/analyze", json=BODY)
    a = r.json()["analysis"]
    assert r.status_code == 200 and a["ok"] is False and a["responses"][0]["answer"] == "just prose"


def test_analyze_validation(make_client):
    c = make_client(FakeController())
    assert c.post("/api/v1/listen/analyze", json={**BODY, "transcript": "  \n "}).status_code == 400
    for bad in ("../x", "a b", "", "x" * 41, "a/b"):
        assert c.post("/api/v1/listen/analyze", json={**BODY, "session_id": bad}).status_code == 400, bad
    assert c.post("/api/v1/listen/analyze", json={**BODY, "runner": "bogus"}).status_code == 400
    assert c.post("/api/v1/listen/analyze", json={"repo_id": "x"}).status_code == 422


def test_analyze_transcript_is_capped_to_the_tail(make_client):
    ctl = FakeController()
    make_client(ctl).post("/api/v1/listen/analyze", json={**BODY, "transcript": "A" * 5000 + "B" * 6000})
    saved = [c for c in ctl.db.calls if c[0] == "msg"][0][3]
    assert len(saved) == 6000 and set(saved) == {"B"}


def test_analyze_cancelled_is_499(make_client):
    r = make_client(FakeController(exc=asyncio.CancelledError())).post("/api/v1/listen/analyze", json=BODY)
    assert r.status_code == 499 and r.json()["detail"] == "cancelled"


def test_analyze_value_error_is_404(make_client):
    r = make_client(FakeController(exc=ValueError("Repository nope not found"))).post("/api/v1/listen/analyze", json=BODY)
    assert r.status_code == 404 and "nope" in r.json()["detail"]


def test_analyze_unbound_is_503():
    listen_routes.get_controller = listen_routes.chat_choice = None
    app = FastAPI()
    app.include_router(listen_routes.router)
    assert TestClient(app).post("/api/v1/listen/analyze", json=BODY).status_code == 503


def test_listen_page_renders():
    app = FastAPI()
    app.include_router(listen_routes.router)
    r = TestClient(app).get("/listen")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "LISTENING IS OFF" in r.text and "/static/js/listen.js?v=" in r.text and "listen.css?v=" in r.text


# ------------------------------------------------------------------ attention guard: topic / relevance
def test_prompt_includes_topic_and_asks_for_relevance():
    p = build_analysis_prompt("x", "", [], "Q3 launch plan")
    assert "MEETING TOPIC" in p and "Q3 launch plan" in p and '"on_topic"' in p and '"relevance"' in p
    assert "MEETING TOPIC" not in build_analysis_prompt("x", "", []) and '"on_topic"' in build_analysis_prompt("x", "", [])
    assert "work-related discussion" in build_analysis_prompt("x", "", [], "  ")
    assert "T" * 200 in build_analysis_prompt("x", "", [], "T" * 500) and "T" * 201 not in build_analysis_prompt("x", "", [], "T" * 500)


def test_parse_on_topic_and_relevance_normalized():
    r = parse_analysis(json.dumps(dict(GOOD, on_topic=False, relevance=0.2)))
    assert r["on_topic"] is False and r["relevance"] == 0.2
    assert parse_analysis(json.dumps(dict(GOOD, on_topic=True, relevance=7)))["relevance"] == 1.0
    assert parse_analysis(json.dumps(dict(GOOD, relevance=-3)))["relevance"] == 0.0
    assert parse_analysis(json.dumps(dict(GOOD, relevance="0.4")))["relevance"] == 0.4
    assert parse_analysis(json.dumps(dict(GOOD, on_topic="false")))["on_topic"] is False
    for junk in ("maybe", None, [], {}, 5, "nan"):
        r = parse_analysis(json.dumps(dict(GOOD, on_topic=junk, relevance=junk)))
        assert r["on_topic"] is True and r["relevance"] == 1.0, junk
    assert parse_analysis('{"relevance": NaN}')["relevance"] == 1.0


def test_parse_without_topic_keys_keeps_legacy_shape_and_fallback_defaults():
    assert "on_topic" not in parse_analysis(json.dumps(GOOD)) and "relevance" not in parse_analysis(json.dumps(GOOD))
    f = parse_analysis("not json at all")
    assert f["on_topic"] is True and f["relevance"] == 1.0


def test_analyze_accepts_topic_and_puts_it_in_the_prompt(make_client):
    ctl = FakeController(answer=json.dumps(dict(GOOD, on_topic=False, relevance=0.1)))
    r = make_client(ctl).post("/api/v1/listen/analyze", json={**BODY, "topic": "Payments migration"})
    assert r.status_code == 200 and r.json()["analysis"]["on_topic"] is False and r.json()["analysis"]["relevance"] == 0.1
    assert "Payments migration" in ctl.seen[0][2]
    ctl2 = FakeController()
    assert make_client(ctl2).post("/api/v1/listen/analyze", json=BODY).status_code == 200 and "MEETING TOPIC" not in ctl2.seen[0][2]
