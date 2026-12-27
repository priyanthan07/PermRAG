"""Admin actions must never hit a target nobody chose, or lock admins out."""

import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient
from streamlit.testing.v1 import AppTest

from permrag.api import deps
from permrag.api.main import create_app

UI_DIR = Path(__file__).resolve().parents[1] / "ui"
sys.path.insert(0, str(UI_DIR))

import api_client

# --- API: no self-deactivation ------------------------------------------------


async def _deactivate(admin, target):
    session = MagicMock(flush=AsyncMock())
    session.execute = AsyncMock(
        return_value=SimpleNamespace(scalar_one_or_none=lambda: target)
    )
    permissions = SimpleNamespace(purge_user_relationships=AsyncMock())

    app = create_app()
    app.dependency_overrides[deps.get_db_session] = lambda: session
    app.dependency_overrides[deps.get_current_user] = lambda: admin
    app.dependency_overrides[deps.get_permission_service] = lambda: permissions
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        response = await client.post(f"/admin/users/{target.id}/deactivate")
    return response, permissions


def _user(*, is_admin: bool):
    return SimpleNamespace(id=uuid.uuid4(), is_admin=is_admin, is_active=True)


async def test_admin_cannot_deactivate_themselves():
    admin = _user(is_admin=True)
    response, permissions = await _deactivate(admin, admin)
    assert response.status_code == 409
    assert admin.is_active is True
    permissions.purge_user_relationships.assert_not_awaited()


async def test_admin_can_deactivate_another_user():
    admin, target = _user(is_admin=True), _user(is_admin=False)
    response, permissions = await _deactivate(admin, target)
    assert response.status_code == 200
    assert target.is_active is False
    permissions.purge_user_relationships.assert_awaited_once_with(
        user_id=target.id, actor_id=admin.id
    )


# --- UI: nothing preselected, confirmations do not carry over -----------------

USERS = [
    {"id": f"u-{n}", "email": f"{n}@example.com", "full_name": n, "is_admin": n == "admin", "is_active": True}
    for n in ("admin", "bob")
]
DEPARTMENTS = [{"id": f"dept-{n}", "name": n, "slug": n} for n in ("eng", "hr")]


@pytest.fixture
def open_page(monkeypatch):
    """Open a console page as an admin, with the API faked. Returns (page, calls)."""
    documents = [{"id": f"d-{n}", "title": n, "external_id": n} for n in ("alpha", "beta")]
    calls: list[tuple[str, str]] = []

    def fake_request(self, method, path, **_):
        if method == "GET":
            return {
                "/health": {"version": "test", "environment": "test"},
                "/admin/users": USERS,
                "/admin/departments": DEPARTMENTS,
                "/admin/documents": list(documents),
            }[path]
        calls.append((method, path))
        documents[:] = [d for d in documents if path != f"/documents/{d['id']}"]
        return {"message": "ok"}

    monkeypatch.setattr(api_client.PermRAGClient, "_request", fake_request)

    def _open(name: str):
        page = AppTest.from_file(str(UI_DIR / "app.py"), default_timeout=60)
        # A unique token keeps the console's short lookup cache per test.
        page.session_state["token"] = uuid.uuid4().hex
        page.session_state["user"] = USERS[0]
        page.run()
        page.radio[0].set_value(name).run()
        assert not page.exception
        return page, calls

    return _open


def _button(page, label):
    return next(b for b in page.button if b.label == label)


def _confirm(page, prefix):
    return next(c for c in page.checkbox if (c.key or "").startswith(prefix))


def test_users_page_starts_with_nothing_selected(open_page):
    page, _ = open_page("Users")
    keys = ("mem_add_user", "mem_add_dept", "mem_rm_user", "mem_rm_dept", "deact_user")
    assert [page.selectbox(key=k).value for k in keys] == [None] * len(keys)
    assert _button(page, "Deactivate").disabled


def test_deactivate_confirmation_resets_when_the_user_changes(open_page):
    page, calls = open_page("Users")
    page.selectbox(key="deact_user").set_value(USERS[1]).run()
    _confirm(page, "deact_confirm").check().run()
    assert not _button(page, "Deactivate").disabled

    page.selectbox(key="deact_user").set_value(USERS[0]).run()
    assert _confirm(page, "deact_confirm").value is False
    assert _button(page, "Deactivate").disabled

    page.selectbox(key="deact_user").set_value(USERS[1]).run()
    _confirm(page, "deact_confirm").check().run()
    _button(page, "Deactivate").click().run()
    assert calls == [("POST", "/admin/users/u-bob/deactivate")]


def test_deleting_a_document_does_not_arm_the_next_one(open_page):
    page, calls = open_page("Sharing & access")
    assert page.selectbox(key="share_doc").value is None

    page.selectbox(key="share_doc").select_index(0).run()
    _confirm(page, "del_confirm").check().run()
    _button(page, "Delete document").click().run()
    assert not page.exception
    assert calls == [("DELETE", "/documents/d-alpha")]

    # Whatever the picker shows now, deleting again needs a new confirmation.
    page.selectbox(key="share_doc").select_index(0).run()
    assert page.selectbox(key="share_doc").value["id"] == "d-beta"
    assert _confirm(page, "del_confirm").value is False
    assert _button(page, "Delete document").disabled


# --- UI: ingest needs an owning department that somebody chose ----------------


@pytest.fixture
def ingested(monkeypatch):
    """Arguments of every ingest_document call the console makes."""
    sent: list[dict] = []
    counts = ("pages_total", "pages_indexed", "pages_skipped", "pages_removed", "chunks_written")

    def fake_ingest(self, **kwargs):
        sent.append(kwargs)
        return dict.fromkeys(counts, 1)

    monkeypatch.setattr(api_client.PermRAGClient, "ingest_document", fake_ingest)
    return sent


def _submit_twice(page, picker, button):
    """Submit without a department, then again after choosing the second one."""
    assert page.selectbox(key=picker).value is None
    _button(page, button).click().run()
    assert not page.exception
    warnings = [w.value for w in page.warning]

    page.selectbox(key=picker).set_value(DEPARTMENTS[1])
    _button(page, button).click().run()
    assert not page.exception
    return warnings


def test_pasted_text_is_not_ingested_until_a_department_is_chosen(open_page, ingested):
    page, _ = open_page("Ingest")
    fields = {t.label: t for t in page.text_input}
    fields["External ID"].set_value("handbook-001")
    fields["Title"].set_value("Handbook")
    page.text_area[0].set_value("Some content")

    warnings = _submit_twice(page, "paste_dept", "Ingest text")
    assert warnings == ["Choose the owning department first."]
    assert [i["owner_department_id"] for i in ingested] == ["dept-hr"]


def test_uploaded_file_is_not_ingested_until_a_department_is_chosen(
    open_page, ingested, monkeypatch
):
    upload = SimpleNamespace(name="notes.txt", getvalue=lambda: b"Some content")
    monkeypatch.setattr("streamlit.file_uploader", lambda *_, **__: [upload])
    page, _ = open_page("Ingest")

    warnings = _submit_twice(page, "upload_dept", "Ingest files")
    assert warnings == ["Choose the owning department first."]
    assert [i["owner_department_id"] for i in ingested] == ["dept-hr"]
