"""One inference path: /kg query and the home-page chat (kg_chat_mode=unified) must send the same messages to the model for the same
library + question + model. A fake chat model records what it receives."""
import types

import pytest

from services.kg import answering, bridge
from services.kg.service import set_service
from kg_fakes import make_corpus, make_service, run

QUESTION = "How many days of annual leave do employees receive?"
REPO_CTX = "--- [PRIMARY_MATCH] File: src/app.py (Chunk #0) ---\nprint('hello')"


@pytest.fixture()
def env(tmp_path, monkeypatch):
    pytest.importorskip("langgraph")
    pytest.importorskip("langchain_chroma")
    try:
        import tiktoken
        tiktoken.get_encoding("cl100k_base")
    except Exception:                                  # offline sandbox: no vocabulary download
        import tiktoken

        class _Enc:
            def encode(self, t, *a, **k):
                return list(range(max(1, len(t) // 4)))
        monkeypatch.setattr(tiktoken, "get_encoding", lambda n: _Enc())
    from langchain_core.messages import AIMessage
    from config.settings import settings
    from services import rag_graph, runners

    root = tmp_path / "lib"
    make_corpus(root)
    other = tmp_path / "unbound"
    other.mkdir()
    svc = make_service()
    svc.answer_complete = None                         # the REAL answer path (runner call), recorded by the fake chat below

    async def setup():
        lib = await svc.create_library("demo", str(root), watch=False, run=False)
        await svc.pipeline.run(lib["library_id"])
        return lib["library_id"]
    lid = run(setup())
    set_service(svc)
    bridge.clear_cache()
    monkeypatch.setattr(settings, "kg_chat_mode", "unified")

    calls = []

    def fake_make_chat(model, **kw):
        class Chat:
            async def ainvoke(self, messages):
                calls.append({"model": model, "runner": runners.current_runner_name(), "temperature": kw.get("temperature"),
                              "messages": [(type(m).__name__, m.content) for m in messages]})
                return AIMessage(content="The answer is 25 days [S1].")
        return Chat()
    monkeypatch.setattr(runners, "make_chat", fake_make_chat)
    monkeypatch.setattr(rag_graph, "make_chat", fake_make_chat)

    class Repo:
        def __init__(self, root_path):
            self.root_path = root_path

    class DB:
        async def get_repo(self, repo_id):
            return {"r1": Repo(str(root)), "r2": Repo(str(other))}.get(repo_id)

        async def list_file_paths(self, repo_id):
            return []

        async def get_thread_attachments(self, thread_id):
            return []

    class Mgr(rag_graph.RAGWorkflowManager):
        def __init__(self):
            self.db_manager = DB()
            self.repo_store = None
            self.code_agent = None
            self.retrieval_meta_by_thread = {}

        async def _attachment_context_node(self, state):
            return {"attachment_context": ""}

        async def _web_context_node(self, state):
            return {"web_context": "", "web_footer": "", "web_query": "", "web_note": "", "web_native": False}

        async def _retrieve_unnamed(self, state, repo_id, question, all_paths):
            return {"context_str": REPO_CTX, "retrieval_meta": {"mode": "vector", "confidence": 1.0, "reasons": [], "job_id": None, "vector_status": "ready"}}

    def chat(repo_id, question, history=(), model="", runner=""):
        """The home chat graph, as the controller drives it (model / runner scopes), with optional earlier turns."""
        from langchain_core.messages import AIMessage as A, HumanMessage as H
        from services.model_calls import model_scope
        from services.runners import runner_scope
        msgs = []
        for role, text in history:
            msgs.append(H(content=text) if role == "user" else A(content=text))
        graph = Mgr().build_graph().compile()

        async def go():
            with model_scope(model), runner_scope(runner):
                return await graph.ainvoke({"messages": msgs + [H(content=question)], "repo_id": repo_id, "thread_id": "fresh", "web_mode": "off"})
        return run(go())

    def kg(question=QUESTION, model="", runner=""):
        return run(svc.query(lid, question, None, model=model, runner=runner))

    yield types.SimpleNamespace(svc=svc, lid=lid, calls=calls, chat=chat, kg=kg, rag_graph=rag_graph, Mgr=Mgr)
    set_service(None)
    bridge.clear_cache()


def test_same_messages_to_the_model(env):
    out = env.kg()
    res = env.chat("r1", QUESTION)
    kg_call, chat_call = env.calls
    assert kg_call["messages"] == chat_call["messages"]                          # (a) byte-identical system + user content
    assert [r for r, _ in kg_call["messages"]] == ["SystemMessage", "HumanMessage"]
    system, user = kg_call["messages"][0][1], kg_call["messages"][1][1]
    assert answering.KG_ANSWER_RULES in system and "[S1]" in user and "[K1]" not in user and user.endswith(f"QUESTION: {QUESTION}")
    assert kg_call["temperature"] == chat_call["temperature"] == 0
    assert res["messages"][-1].content.startswith("The answer is 25 days")
    assert out["answer"].startswith("The answer is 25 days")
    fp = out["context_fingerprint"]
    assert fp and fp == res["retrieval_meta"]["kg"]["fingerprint"]               # fingerprint shown by both UIs
    assert res["retrieval_meta"]["mode"] == "kg"


def test_context_blocks_and_sids_identical(env):
    out = env.kg()
    res = env.chat("r1", QUESTION)
    ctx = answering.AnswerContext.from_state(res["kg_context"])
    sids = [b["sid"] for b in ctx.blocks]
    assert sids and sids == [c["sid"] for c in out["citations"]] == [f"S{i}" for i in range(1, len(sids) + 1)]
    direct = run(answering.build_context(env.lid, QUESTION, service=env.svc))
    assert [b["text"] for b in direct.blocks] == [b["text"] for b in ctx.blocks]
    assert direct.fingerprint == ctx.fingerprint == out["context_fingerprint"]


def test_history_is_appended_separately(env):
    env.kg()
    env.chat("r1", QUESTION, history=[("user", "hello there"), ("assistant", "hi, ask me about the library")])
    kg_call, chat_call = env.calls
    k_sys, k_user = kg_call["messages"][0][1], kg_call["messages"][1][1]
    c_sys, c_user = chat_call["messages"][0][1], chat_call["messages"][1][1]
    assert k_sys == c_sys and c_user.startswith(k_user)                          # (c) the shared part is identical, byte for byte
    tail = c_user[len(k_user):]
    assert answering.EXTRAS_OPEN in tail and "User: hello there" in tail and "Assistant: hi, ask me about the library" in tail
    assert "hello there" not in k_user


def test_not_bound_repo_flow_unchanged(env, monkeypatch):
    from langchain_core.messages import HumanMessage
    monkeypatch.setattr(env.rag_graph, "now_str", lambda: "2026-01-01 00:00")
    res = env.chat("r2", QUESTION)
    (call,) = env.calls
    assert "kg" not in res["retrieval_meta"] and not res.get("kg_context")
    state = {"repo_id": "r2", "thread_id": "fresh", "messages": [HumanMessage(content=QUESTION)], "context_str": REPO_CTX, "web_mode": "off"}
    expected = env.Mgr()._system_prompt(state)                                   # the unchanged prompt builder
    assert call["messages"] == [("SystemMessage", expected), ("HumanMessage", QUESTION)]
    assert call["temperature"] == 0.1                                            # legacy sampling untouched
    assert answering.KG_ANSWER_RULES not in expected and "KNOWLEDGE LIBRARY" not in expected and REPO_CTX in expected


def test_same_model_and_runner_when_the_client_passes_them(env):
    env.kg(model="gemma-test:1b", runner="cloudflare")
    env.chat("r1", QUESTION, model="gemma-test:1b", runner="cloudflare")
    kg_call, chat_call = env.calls
    assert (kg_call["model"], kg_call["runner"]) == (chat_call["model"], chat_call["runner"]) == ("gemma-test:1b", "cloudflare")
    env.calls.clear()
    env.kg()
    env.chat("r1", QUESTION)
    assert (env.calls[0]["model"], env.calls[0]["runner"]) == (env.calls[1]["model"], env.calls[1]["runner"])     # defaults resolve identically


def test_named_file_request_keeps_the_repository_flow(env, monkeypatch):
    class DB2(env.Mgr().db_manager.__class__):
        async def list_file_paths(self, repo_id):
            return ["src/app.py"]

        async def get_file_chunks(self, repo_id, p):
            return [{"content": "print('x')"}]

    class M2(env.Mgr):
        def __init__(self):
            super().__init__()
            self.db_manager = DB2()
    from langchain_core.messages import HumanMessage
    graph = M2().build_graph().compile()
    res = run(graph.ainvoke({"messages": [HumanMessage(content="explain app.py")], "repo_id": "r1", "thread_id": "t", "web_mode": "off"}))
    assert res["retrieval_meta"]["mode"] == "named" and "[FULL_FILE" in res["context_str"] and answering.KG_ANSWER_RULES not in env.calls[0]["messages"][0][1]
