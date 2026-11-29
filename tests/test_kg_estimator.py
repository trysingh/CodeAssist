from services.kg.estimator import STAGES, ThroughputMeter
from kg_fakes import make_corpus, make_service, run


def test_estimate_defaults_for_unprocessed_library(tmp_path):
    root = tmp_path / "lib"
    make_corpus(root)
    (root / "a.png").write_bytes(b"x")
    svc = make_service()

    async def go():
        lib = await svc.create_library("demo", str(root), watch=False, run=False)
        return await svc.estimate(lib["library_id"])
    est = run(go())
    names = [s["stage"] for s in est["stages"]]
    assert [n for n in names if n in STAGES] == [s for s in STAGES if s in names] and "SCAN" in names and "PARSE_OCR" in names
    assert "GRAPH_SYNC" not in names                                    # Neo4j not configured
    parse = next(s for s in est["stages"] if s["stage"] == "PARSE")
    assert parse["pending_items"] == 6 and parse["basis"] == "default"
    ocr = next(s for s in est["stages"] if s["stage"] == "PARSE_OCR")
    assert ocr["pending_items"] == 1 and ocr["eta_s"] > 0 and ocr["basis"] in ("default", "measured")
    assert est["total_eta_s"] >= est["ready_for_inference_eta_s"] > 0
    assert est["cpu_count"] and est["max_llm_concurrency"] == 2


def test_meter_ewma_and_measured_basis(tmp_path):
    root = tmp_path / "lib"
    make_corpus(root)
    svc = make_service()

    async def go():
        lib = await svc.create_library("demo", str(root), watch=False, run=False)
        lid = lib["library_id"]
        await svc.pipeline.run(lid)
        rates = await svc.meter.rates()
        await svc.meter.record("PARSE", 10, 1000, 5.0)
        await svc.meter.record("PARSE", 10, 1000, 1.0)
        after = (await svc.meter.rates())["PARSE"]
        return rates, after, await svc.estimate(lid)
    rates, after, est = run(go())
    assert {"SCAN", "PARSE", "ONTOLOGY"} <= set(rates) and rates["ONTOLOGY"]["llm_calls"] >= 1
    assert after["items"] == rates["PARSE"]["items"] + 20 and after["ewma_item_s"] is not None
    assert next(s for s in est["stages"] if s["stage"] == "PARSE")["basis"] in ("measured", "default")
