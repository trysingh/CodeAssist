from services.kg import lineage as L


def test_normalize_title_variants_are_equal():
    names = ["Leave_Policy_v2.docx", "leave policy v1 (final).pdf", "Leave-Policy-2024-03-01.md", "LEAVE POLICY rev C.txt", "leave_policy_draft.md"]
    assert {L.normalize_title(n) for n in names} == {"leave policy"}


def test_version_signals():
    sig = L.extract_version_signals("x.md", "# T\nVersion 2.1\nEffective from: 1 March 2024\nLast updated: 2024-02-01\nSupersedes: v2.0\n")
    assert sig.version_tuple == (2, 1) and sig.version_label == "2.1"
    assert sig.effective_date == "2024-03-01" and sig.published_date == "2024-02-01" and sig.supersedes.startswith("v2.0")
    assert L.extract_version_signals("p_rev_C.md", "").version_tuple == (3,)
    assert L.extract_version_signals("p.md", "DRAFT\nsomething").status_hint == "Draft"
    assert L.extract_version_signals("p.md", "DEPRECATED: do not use").status_hint == "Deprecated"
    assert L.extract_version_signals("p_v3.md", "x").version_label == "3"


def test_minhash_near_duplicates_and_distinct():
    base = " ".join(f"word{i % 37} token{i % 11}" for i in range(400))
    edited = base.replace("word3 ", "changed ", 1)
    other = " ".join(f"zzz{i} qqq{i * 7}" for i in range(400))
    a, b, c = (L.minhash_signature(L.shingles(t)) for t in (base, edited, other))
    assert L.jaccard_est(a, b) >= 0.8 and L.jaccard_est(a, c) < 0.2
    assert L.minhash_signature(L.shingles(base)) == a                    # deterministic


def test_families_by_title_and_near_duplicate():
    text = " ".join(f"clause{i} applies to employees number{i * 3}" for i in range(300))
    docs = [
        {"doc_id": "a/leave_v1.md", "normalized_title": "leave", "dir": "a", "minhash": L.minhash_signature(L.shingles("alpha " * 50)), "family_id": None, "mtime": 1},
        {"doc_id": "a/leave_v2.md", "normalized_title": "leave", "dir": "a", "minhash": L.minhash_signature(L.shingles("beta " * 50)), "family_id": None, "mtime": 2},
        {"doc_id": "a/leaves.md", "normalized_title": "leaves", "dir": "a", "minhash": None, "family_id": None, "mtime": 3},
        {"doc_id": "x/one.md", "normalized_title": "totally different", "dir": "x", "minhash": L.minhash_signature(L.shingles(text)), "family_id": None, "mtime": 4},
        {"doc_id": "y/two.md", "normalized_title": "unrelated name", "dir": "y", "minhash": L.minhash_signature(L.shingles(text + " extra")), "family_id": None, "mtime": 5},
        {"doc_id": "z/solo.md", "normalized_title": "solo", "dir": "z", "minhash": None, "family_id": None, "mtime": 6},
    ]
    fam = L.assign_families(docs, salt="lib")
    assert fam["a/leave_v1.md"] == fam["a/leave_v2.md"] == fam["a/leaves.md"]
    assert fam["x/one.md"] == fam["y/two.md"]
    assert len({fam["a/leave_v1.md"], fam["x/one.md"], fam["z/solo.md"]}) == 3
    # stability: existing family ids are kept and new docs join them
    docs[0]["family_id"] = fam["a/leave_v1.md"]
    docs.append({"doc_id": "a/leave_v3.md", "normalized_title": "leave", "dir": "a", "minhash": None, "family_id": None, "mtime": 9})
    fam2 = L.assign_families(docs, salt="lib")
    assert fam2["a/leave_v3.md"] == fam["a/leave_v1.md"] and fam2["x/one.md"] == fam["x/one.md"]


def _m(vid, tup=None, th=None, eff=None, hint="", dead=False, mtime=0):
    return {"version_id": vid, "text_hash": th or vid, "version_tuple": tup, "effective_date": eff, "effective_from": eff or "2024-01-01",
            "published_date": None, "mtime": mtime, "ingested_at": "2024-01-01T00:00:00", "status_hint": hint, "tombstoned": dead}


def test_ordering_and_status_resolution():
    ms = [_m("v2", (2,), eff="2024-06-01"), _m("v1", (1,), eff="2023-01-01"), _m("v3d", (3,), hint="Draft", eff="2024-09-01")]
    up = L.resolve_family(ms, "2025-01-01T00:00:00")
    assert up["v2"]["status"] == "Active" and up["v2"]["effective_to"] is None
    assert up["v1"]["status"] == "Superseded" and up["v1"]["superseded_by"] == "v2" and up["v1"]["effective_to"] == "2024-06-01"
    assert up["v3d"]["status"] == "Draft"
    assert [up[v]["version_order"] for v in ("v1", "v2", "v3d")] == [1, 2, 3]


def test_deprecated_tombstone_and_duplicates():
    up = L.resolve_family([_m("a", (1,)), _m("b", (2,), hint="Deprecated"), _m("c", (3,), dead=True), _m("d", (1,), th="a")], "2025-01-01T00:00:00")
    assert up["b"]["status"] == "Deprecated"
    assert up["c"]["status"] == "Tombstoned" and up["c"]["valid_to"]
    assert up["d"]["status"] == "Duplicate" and up["d"]["duplicate_of"] == "a"
    assert up["a"]["status"] == "Active"


# ------------------------------------------------------------------ family over-merge regression
def _doc(name, d="d", sig=None, fam=None, mtime=1):
    return {"doc_id": f"{d}/{name}", "normalized_title": L.normalize_title(name), "dir": d, "minhash": sig, "family_id": fam, "mtime": mtime}


def _fams(*names, d="d"):
    docs = [_doc(n, d, mtime=i) for i, n in enumerate(names)]
    return [L.assign_families(docs, salt="lib")[x["doc_id"]] for x in docs]


def test_numbers_are_identity_not_versions():
    a, b = _fams("Doc_100_v1.md", "Doc_101_v1.md")
    assert a != b
    a, b = _fams("2.1 ACID Properties.docx", "2.2 ACID Properties.docx")
    assert a != b
    a, b = _fams("4.1 Migrations.docx", "4.2 Migrations.docx", "5.0.7 Distributed Tracing.docx")[:2]
    assert a != b


def test_version_and_date_noise_still_merges():
    a, b = _fams("Leave_Policy_v1.docx", "leave policy v2 (final).pdf")
    assert a == b
    a, b = _fams("Travel Allowance 2024-03-01.html", "Travel-Allowance-2025-06-01.html")
    assert a == b


def test_no_transitive_chaining():
    names = [f"a{i}.md" for i in range(1, 51)]
    assert len(set(_fams(*names))) == 50
    names = [f"Doc_{i}_v{v}.md" for i in range(400) for v in (1, 2)]
    assert len(set(_fams(*names))) == 400


def test_renamed_copy_merges_but_numbered_boilerplate_does_not():
    text = " ".join(f"clause{i} applies to employees number{i * 3}" for i in range(300))
    sig = L.minhash_signature(L.shingles(text))
    docs = [_doc("Alpha Handbook.md", "x", sig), _doc("Completely Renamed.md", "y", sig)]
    fam = L.assign_families(docs, salt="lib")
    assert fam["x/Alpha Handbook.md"] == fam["y/Completely Renamed.md"]
    boiler = " ".join(f"standard boilerplate sentence {i} about governance" for i in range(300))
    s1 = L.minhash_signature(L.shingles(boiler + " " + " ".join(f"unique one {i} apple" for i in range(33))))
    s2 = L.minhash_signature(L.shingles(boiler + " " + " ".join(f"unique two {i} pear" for i in range(33))))
    assert 0.8 <= L.jaccard_est(s1, s2) < 0.95
    docs = [_doc("2.1 Controls.md", "x", s1), _doc("2.2 Controls.md", "y", s2)]
    fam = L.assign_families(docs, salt="lib")
    assert fam["x/2.1 Controls.md"] != fam["y/2.2 Controls.md"]
    docs = [_doc("Controls.md", "x", s1), _doc("Other Name.md", "y", s2)]      # no numbers -> normal threshold
    fam = L.assign_families(docs, salt="lib")
    assert fam["x/Controls.md"] == fam["y/Other Name.md"]


def test_remap_keeps_majority_ids_and_reports_splits():
    new = {"a": "n1", "b": "n1", "c": "n1", "d": "n2", "e": "n3"}
    old = {"a": "F", "b": "F", "c": "F", "d": "F", "e": "F"}
    final, splits = L.remap_families(new, old, salt="s")
    assert final["a"] == final["b"] == final["c"] == "F"
    assert len({final["d"], final["e"], "F"}) == 3
    assert len(splits) == 1 and splits[0]["old"] == "F" and len(splits[0]["new"]) == 3
