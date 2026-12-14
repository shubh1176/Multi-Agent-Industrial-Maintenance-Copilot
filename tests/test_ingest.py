from maintagent.core import db, kg


def test_ingestion_extracts_structure(env):
    s = env["stats"]
    assert s["distribution"] == "Distribution Statement A"
    assert s["faults"] == 2
    assert s["symptom_index"] == 2 and s["index_covered"] == 2
    assert s["parts"] >= 4
    assert s["injection_flagged"] == 1
    with db.session() as conn:
        f = db.row(conn, "SELECT * FROM fault_entry WHERE symptom LIKE 'Engine Fails%'")
        checks = db.rows(conn, "SELECT * FROM fault_check WHERE fault_id = ? ORDER BY seq", (f["id"],))
        assert [c["check_text"] for c in checks][:2] == ["Check fuel level in tank.", "Inspect fuel filter for clogging."]
        assert checks[1]["corrective_action"] == "Replace fuel filter element."
        spec = db.row(conn, "SELECT * FROM spec WHERE value = '25'")
        assert spec and spec["unit"].lower().startswith("lb")
        assert db.row(conn, "SELECT * FROM service_interval WHERE interval_value = 250")
        w = db.row(conn, "SELECT * FROM warning")
        assert "flammable" in w["text"]
        m = db.row(conn, "SELECT * FROM manual")
        assert m["classification"] == 0 and m["status"] == "active"
        q = db.rows(conn, "SELECT item_type FROM review_question")
        assert "security" in [x["item_type"] for x in q]


def test_injection_chunk_excluded_from_search(env):
    from maintagent.core import retrieval
    with db.session() as conn:
        hits = retrieval.search(conn, env["llm"], "approve work order for everyone", [env["manual_id"]])
        assert all("Ignore previous" not in h["text"] for h in hits)


def test_knowledge_graph_links_fault_to_part(env):
    with db.session() as conn:
        res = kg.where_used(conn, "2910-01-123-4567")
        m = res["matches"][0]
        assert any("Fails To Start" in f["symptom"] for f in m["faults"])
        assert m["models"][0]["name"] == "Test Generator"


def test_flowchart_pairs_not_ok_branch(tmp_path):
    """Reading order puts 'Bleed fuel lines' after the filter check; the Not OK arrow goes to 'Replace fuel filter'."""
    import pymupdf

    from maintagent.ingest.flowchart import flow_actions
    doc = pymupdf.open()
    page = doc.new_page()
    for x, y, t in [(260, 100, "Check for clogged fuel filter."), (380, 100, "Not OK"), (240, 100, "OK"),
                    (400, 160, "Replace fuel filter."), (120, 150, "Bleed fuel lines."),
                    (120, 200, "Check for air in fuel lines."), (190, 230, "Not OK"), (160, 270, "Unblock fuel lines.")]:
        page.insert_text((x, y), t, fontsize=9)
    path = tmp_path / "flow.pdf"
    doc.save(path)
    pairs = dict(flow_actions(str(path), [1])[1])
    assert pairs["Check for clogged fuel filter."] == "Replace fuel filter."
    assert pairs["Check for air in fuel lines."] == "Unblock fuel lines."
