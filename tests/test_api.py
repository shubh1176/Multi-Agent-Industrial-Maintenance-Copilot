from fastapi.testclient import TestClient

from maintagent.api.main import app


def test_api_end_to_end(env):
    c = TestClient(app)
    H = lambda who: {"Authorization": f"Bearer {env['tokens'][who]}"}  # noqa: E731
    assert c.get("/me").status_code == 401
    assert c.get("/me", headers=H("tech")).json()["role"] == "technician"
    assert c.get("/audit/verify", headers=H("tech")).status_code == 403
    sid = c.post("/sessions", json={"asset_id": env["asset_id"]}, headers=H("tech")).json()["session_id"]
    r = c.post(f"/sessions/{sid}/messages", json={"text": "engine fails to start"}, headers=H("tech")).json()
    assert r["kind"] == "question"
    for _ in range(5):
        if r["kind"] != "question":
            break
        found = "battery" in r["text"].lower()
        r = c.post(f"/sessions/{sid}/messages", json={"text": "not ok" if found else "ok"}, headers=H("tech")).json()
    assert r["kind"] == "diagnosis" and "battery" in r["text"].lower()
    wid = c.post(f"/sessions/{sid}/work_order", headers=H("tech")).json()["work_order_id"]
    assert c.post(f"/work_orders/{wid}/decision", json={"approve": True}, headers=H("tech")).status_code == 403
    assert c.post(f"/work_orders/{wid}/decision", json={"approve": True}, headers=H("sup")).json()["ok"]
    assert c.post(f"/work_orders/{wid}/close", json={"root_cause": "Battery voltage low"}, headers=H("tech")).json()["ok"]
    assert c.get("/fleet/readiness", headers=H("sup")).json()["ready"] >= 1
    assert c.get("/audit/verify", headers=H("admin")).json()["ok"]
    assert c.get(f"/manuals/{env['manual_id']}/page/3.png", headers=H("tech")).headers["content-type"] == "image/png"
    assert c.post("/vision/damage", files={"file": ("x.jpg", b"123")}, headers=H("tech")).status_code in (200, 503)
