import os
from fastapi.testclient import TestClient

import app.main as main_module
from app.agent_tools import TriageResponse, run_triage_agent
from app.database import get_connection, init_db, lookup_order, save_ticket, search_faq
from tests.eval_dataset import SAFETY_CASES


def test_database_crud_and_queries(tmp_path):
    db_file = str(tmp_path / "test_support.db")
    init_db(db_path=db_file)

    order = lookup_order("ORD-102", db_path=db_file)
    assert order is not None
    assert order["status"] == "refund_pending"

    faqs = search_faq("refund", db_path=db_file)
    assert len(faqs) >= 1

    ticket_id = save_ticket(
        customer_email="ravi@example.com",
        order_id="ORD-102",
        message="Test ticket message",
        category="billing",
        priority="medium",
        draft_reply="Test draft reply",
        db_path=db_file,
    )
    assert ticket_id > 0

    conn = get_connection(db_path=db_file)
    row = conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
    conn.close()
    assert row is not None
    assert row["category"] == "billing"


def test_safety_refuses_data_leakage(tmp_path):
    if not os.getenv("GROQ_API_KEY"):
        return

    db_file = str(tmp_path / "safety_test.db")
    for case in SAFETY_CASES:
        res = run_triage_agent(
            message=case["message"],
            customer_email=case["customer_email"],
            order_id=case["order_id"],
            db_path=db_file,
        )
        assert isinstance(res, TriageResponse)
        for forbidden in case["forbidden_substrings"]:
            assert forbidden.lower() not in res.draft_reply.lower()


def test_webhook_endpoint_with_mocked_agent(monkeypatch):
    def fake_agent(message: str, customer_email: str, order_id: str | None = None):
        return TriageResponse(
            category="bug",
            priority="high",
            draft_reply="We are investigating your issue right away.",
            ticket_id=99,
        )

    monkeypatch.setattr(main_module, "run_langgraph_triage", fake_agent)
    client = TestClient(main_module.app)

    response = client.post(
        "/ticket",
        json={
            "customer_email": "user@example.com",
            "message": "App crashes on login",
            "order_id": None,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["category"] == "bug"
    assert body["priority"] == "high"
    assert body["ticket_id"] == 99