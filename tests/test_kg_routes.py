import pytest

fastapi = pytest.importorskip("fastapi")
testclient = pytest.importorskip("fastapi.testclient")

from kg_fakes import make_corpus, make_service


def test_routes_smoke(tmp_path):
    from fastapi import FastAPI
    from views import kg_routes
    root = tmp_path / "lib"
    make_corpus(root)
    svc = make_service()
    kg_routes.set_service(svc)
    app = FastAPI()
    app.include_router(kg_routes.router)
    try:
        with testclient.TestClient(app) as c:
            assert c.get("/kg").status_code == 200 and "Knowledge Library" in c.get("/kg").text
            assert c.post("/api/v1/kg/libraries", json={"name": "x", "root_path": str(tmp_path / "nope")}).status_code == 400
            r = c.post("/api/v1/kg/libraries", json={"name": "demo", "root_path": str(root), "watch": False, "run": True})
            assert r.status_code == 200, r.text
            lid = r.json()["library_id"]
            assert c.post("/api/v1/kg/libraries", json={"name": "dup", "root_path": str(root)}).status_code == 409
            import time
            for _ in range(200):
                st = c.get(f"/api/v1/kg/libraries/{lid}").json()
                if not st["running"]:
                    break
                time.sleep(0.1)
            assert st["counts"]["versions"] == 6 and st["ontology_version"] and st["ready_for_inference"]
            ttl = c.get(f"/api/v1/kg/libraries/{lid}/ontology", params={"format": "ttl"})
            assert ttl.status_code == 200 and ttl.headers["content-type"].startswith("text/turtle") and "owl:Class" in ttl.text
            for fmt in ("json", "jsonld", "cypher", "shacl"):
                assert c.get(f"/api/v1/kg/libraries/{lid}/ontology", params={"format": fmt}).status_code == 200
            assert c.get(f"/api/v1/kg/libraries/{lid}/ontology", params={"format": "bad"}).status_code == 400
            assert len(c.get(f"/api/v1/kg/libraries/{lid}/ontology/versions").json()["versions"]) == 1
            assert len(c.get(f"/api/v1/kg/libraries/{lid}/families").json()["families"]) == 3
            ev = c.get(f"/api/v1/kg/libraries/{lid}/events", params={"after": 0, "limit": 5}).json()
            assert len(ev["events"]) == 5 and ev["last_id"] >= 5
            assert c.get(f"/api/v1/kg/libraries/{lid}/estimate").json()["stages"]
            q = c.post(f"/api/v1/kg/libraries/{lid}/query", json={"question": "annual leave days"}).json()
            assert q["citations"] and q["route"]["kind"] == "local"
            assert c.post(f"/api/v1/kg/libraries/{lid}/neo4j/sync").json()["status"] == "skipped"
            assert c.get("/api/v1/kg/libraries/nope").status_code == 404
            assert c.post(f"/api/v1/kg/libraries/{lid}/runs", json={"mode": "bogus"}).status_code == 400
            assert c.post("/api/v1/kg/runs/none/cancel").status_code == 404
            assert c.delete(f"/api/v1/kg/libraries/{lid}").json()["deleted"]
            assert c.get("/api/v1/kg/libraries").json()["libraries"] == []
    finally:
        kg_routes.set_service(None)
