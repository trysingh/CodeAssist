"""Shared fakes / fixtures for the Knowledge Library tests (no network, no real LLM)."""
import asyncio
import os
import uuid
from pathlib import Path

from services.kg.config import KGSettings
from services.kg.llm import LLMClient
from services.kg.service import KnowledgeLibraryService

ONTOLOGY = {
    "classes": [
        {"name": "Policy", "parent": "Entity", "description": "A company policy", "synonyms": ["policies", "rule"], "examples": ["Annual Leave"]},
        {"name": "Role", "parent": "Entity", "description": "A job role", "synonyms": ["position"]},
        {"name": "LeavePolicy", "parent": "Policy", "description": "Leave rules"},
    ],
    "object_properties": [{"name": "APPROVES", "domain": "Role", "range": "Policy", "description": "role approves policy"}],
    "datatype_properties": [{"name": "notice_days", "domain": "Policy", "datatype": "integer"}],
}
EXTRACTION = {
    "entities": [{"name": "Annual Leave", "class": "Policy", "chunk": 1}, {"name": "HR Manager", "class": "Role", "chunk": 1},
                 {"name": "Bogus Thing", "class": "Gizmo", "chunk": 1}],
    "relations": [{"subject": "HR Manager", "predicate": "APPROVES", "object": "Annual Leave", "chunk": 1, "confidence": 0.9},
                  {"subject": "HR Manager", "predicate": "FLIES", "object": "Annual Leave", "chunk": 1}],
}


class FakeLLM(LLMClient):
    """Canned answers keyed on the 'TASK:' marker at the top of each prompt."""

    def __init__(self, ocr_text="# Scanned Memo\n\nThe quarterly zebra audit is mandatory.", **kw):
        super().__init__(enabled=True, **kw)
        self.prompts = []
        self.ocr_text = ocr_text

    async def _json_impl(self, prompt, phase):
        self.prompts.append(prompt)
        if prompt.startswith("TASK: ONTOLOGY_INDUCTION"):
            return ONTOLOGY
        if prompt.startswith("TASK: ENTITY_EXTRACTION"):
            return EXTRACTION
        return None

    async def _text_impl(self, prompt, phase):
        self.prompts.append(prompt)
        if prompt.startswith("TASK: ANSWER"):
            return "Answer grounded in [S1]."
        if prompt.startswith("TASK: DIFF_SUMMARY"):
            return "- notice period changed"
        return "OK"

    async def _ocr_impl(self, image, mime):
        return self.ocr_text


def make_service(llm=None, **cfg_kw):
    cfg = KGSettings(db_name=f"kg_test_{uuid.uuid4().hex[:8]}.db", enable_vectors=False, reconcile_interval_s=0, **cfg_kw)
    svc = KnowledgeLibraryService(cfg=cfg, llm=llm if llm is not None else FakeLLM(), vector=None)

    async def _complete(system, user, model, runner):      # the answer step goes through the fake LLM (prompt recorded as 'TASK: ANSWER ...')
        return await svc.llm.text("TASK: ANSWER\n" + system + "\n\n" + user, "KG_ANSWER")
    svc.answer_complete = _complete
    return svc


def write(root: Path, rel: str, text: str, mtime=None):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    if mtime:
        os.utime(p, (mtime, mtime))
    return p


def make_corpus(root: Path):
    """3 families x 2 versions: markdown, html and plain text."""
    write(root, "policies/leave_policy_v1.md", "# Leave Policy\n\nVersion 1.0\nEffective: 2023-01-01\n\n## Entitlement\n\nEmployees receive 20 days of annual leave per year. "
          "The HR Manager approves every leave request.\n\n## Notice\n\nA notice period of 14 days applies to leave requests.\n")
    write(root, "policies/leave_policy_v2.md", "# Leave Policy\n\nVersion 2.0\nEffective: 2024-06-01\n\n## Entitlement\n\nEmployees receive 25 days of annual leave per year. "
          "The HR Manager approves every leave request.\n\n## Notice\n\nA notice period of 30 days applies to leave requests.\n")
    write(root, "finance/expense_claims_v1.html", "<html><head><title>Expense Claims</title></head><body><h1>Expense Claims</h1><p>Version 1.0. Effective: 2023-02-01.</p>"
          "<h2>Limits</h2><p>Meals are reimbursed up to 40 dollars per day. Receipts are mandatory for the Finance Controller.</p></body></html>")
    write(root, "finance/expense_claims_v2.html", "<html><head><title>Expense Claims</title></head><body><h1>Expense Claims</h1><p>Version 2.0. Effective: 2024-07-01.</p>"
          "<h2>Limits</h2><p>Meals are reimbursed up to 60 dollars per day. Receipts are mandatory for the Finance Controller.</p></body></html>")
    write(root, "travel/travel_rules_v1.txt", "Travel Rules\nVersion 1.0\nEffective: 2023-03-01\n\nFlights must be booked in economy class. Hotels are capped at 150 dollars per night.\n")
    write(root, "travel/travel_rules_v2.txt", "Travel Rules\nVersion 2.0\nEffective: 2024-08-01\n\nFlights over six hours may be booked in premium economy. Hotels are capped at 200 dollars per night.\n")


def run(coro):
    return asyncio.run(coro)
