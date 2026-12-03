"""Community's adapter, task and workflow endpoints, through the running app with real auth.

These replace editions/community/src/tests/integration/test_api_endpoints.py, which nothing ran: it
patched dependencies FastAPI had already captured, called routes without their trailing slash, and
hit routes Community doesn't serve (POST /adapters/availability, /analytics/*). Each intent it had
that no gated test covered is asserted here, against the real routes:
- adapter discovery answers adapters/total/edition/categories, and a category filter keeps to it;
- availability splits known adapter ids from unknown ones;
- a created task is listed, pending;
- a created workflow is listed;
- a caller with no token is refused (401).
Login is covered by business tests/integration/test_login_non_default_tenant.py; analytics is a
Business surface (test_analytics_tools.py).

Runs inside the Community container (make test-integration-community) against its own app.
"""
import os
import uuid

import httpx
import pytest

BASE = os.getenv("COMMUNITY_SELF_URL", "http://localhost:8000")
AUTH = {"Authorization": f"Bearer {os.getenv('DEV_TOKEN', 'dev-token-for-testing')}"}


@pytest.fixture
def client():
    with httpx.Client(base_url=BASE, headers=AUTH, timeout=30.0) as c:
        assert c.get("/health").status_code == 200, f"the Community app isn't answering at {BASE}"
        yield c


def test_discovery_answers_its_shape_and_a_category_keeps_to_it(client):
    everything = client.get("/api/v1/adapters/discover")
    assert everything.status_code == 200, everything.text
    body = everything.json()
    assert {"adapters", "total", "edition", "categories"} <= set(body)
    assert body["total"] == len(body["adapters"]) > 0

    ai = client.get("/api/v1/adapters/discover", params={"category": "ai"}).json()
    assert ai["adapters"] and {a["category"] for a in ai["adapters"]} == {"ai"}
    assert ai["total"] < body["total"]


def test_availability_splits_known_adapters_from_unknown_ones(client):
    known = client.get("/api/v1/adapters/discover").json()["adapters"][0]["id"]
    unknown = f"no-such-adapter-{uuid.uuid4().hex[:6]}"
    r = client.post("/api/v1/adapters/check-availability", json={"adapter_ids": [known, unknown]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert known in body["available"] and unknown in body["unavailable"]
    assert body["edition"] == "community"


def test_a_created_task_is_listed_pending(client):
    # Community serves only list and create for tasks (tasks_simple); fetching one by id is a gap on
    # the fix-queue. Business and Enterprise serve GET /tasks/{id}.
    name = f"endpoint-test-{uuid.uuid4().hex[:8]}"
    created = client.post("/api/v1/tasks/", json={"name": name, "description": "from the endpoint test"})
    assert created.status_code in (200, 201), created.text
    task = created.json()
    assert task["name"] == name and task["status"] == "pending"
    listed = {t["id"]: t for t in client.get("/api/v1/tasks/", params={"limit": 1000}).json()}
    assert task["id"] in listed and listed[task["id"]]["status"] == "pending"


def test_a_created_workflow_is_listed(client):
    name = f"endpoint-test-{uuid.uuid4().hex[:8]}"
    created = client.post("/api/v1/workflows/", json={"name": name, "definition": {"nodes": [], "edges": []}})
    assert created.status_code in (200, 201), created.text
    workflow_id = created.json()["id"]
    try:
        listed = client.get("/api/v1/workflows/", params={"limit": 500})
        assert listed.status_code == 200, listed.text
        rows = listed.json()
        rows = rows if isinstance(rows, list) else rows.get("workflows", [])
        assert workflow_id in {str(w["id"]) for w in rows}
    finally:
        client.delete(f"/api/v1/workflows/{workflow_id}")


@pytest.mark.parametrize("path", ["/api/v1/workflows/", "/api/v1/tasks/", "/api/v1/adapters/discover"])
def test_no_token_is_refused(path):
    with httpx.Client(base_url=BASE, timeout=30.0) as anonymous:
        assert anonymous.get(path).status_code == 401
