"""HTTP-level tests for the FastAPI service, run on the committed demo checkpoints."""
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "app" / "samples"
IMG1 = (SAMPLES / "synthetic_fingerA_1.png").read_bytes()
IMG2 = (SAMPLES / "synthetic_fingerA_2.png").read_bytes()
BLANK = cv2.imencode(".png", np.full((120, 100), 200, np.uint8))[1].tobytes()
TINY = cv2.imencode(".png", np.random.default_rng(0).integers(0, 255, (20, 20), np.uint8))[1].tobytes()
ADMIN = "admin-test-key"
CLIENT = "client-test-key"

pytestmark = pytest.mark.skipif(not (ROOT / "checkpoints/demo/encoder_fp16.pt").exists(),
                                reason="demo checkpoints not present")


@pytest.fixture
def make_client(tmp_path, monkeypatch):
    def _make(demo=True, api_keys="", admin=ADMIN, rate=0):
        monkeypatch.setenv("REVOPRINT_DB", str(tmp_path / "api.db"))
        monkeypatch.setenv("REVOPRINT_DEMO", "1" if demo else "0")
        monkeypatch.setenv("REVOPRINT_API_KEYS", api_keys)
        monkeypatch.setenv("REVOPRINT_ADMIN_KEY", admin)
        monkeypatch.setenv("REVOPRINT_RATE_LIMIT", str(rate))
        from api.main import app
        return TestClient(app)
    return _make


@pytest.fixture
def client(make_client):
    with make_client() as c:
        yield c


def img(b):
    return {"image": ("f.png", b, "image/png")}


def enroll(c, uid, image=IMG1, consent=True, headers=None):
    return c.post(f"/v1/users/{uid}/enroll", files=img(image),
                  data={"consent": str(consent).lower()}, headers=headers)


def verify(c, uid, token, image=IMG2, action="verify", headers=None):
    return c.post(f"/v1/users/{uid}/{action}", files=img(image), data={"key_token": token},
                  headers=headers)


def wrong(token):
    return "0" * 16 if token != "0" * 16 else "1" * 16


def test_health_and_web_page(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["auth_required"] is False
    page = client.get("/")
    assert page.status_code == 200 and "RevoPrint" in page.text
    assert "script-src 'self'" in page.headers["content-security-policy"]
    assert client.get("/static/app.js").status_code == 200
    assert "x-request-id" in page.headers


def test_enroll_verify_revoke_flow(client):
    r = enroll(client, "alice")
    assert r.status_code == 201
    token = r.json()["key_token"]
    assert len(token) == 16 and r.json()["key_version"] == 1

    ok = verify(client, "alice", token).json()
    assert ok["match"] is True and ok["score"] >= ok["threshold"]
    bad = verify(client, "alice", wrong(token)).json()
    assert bad["match"] is False and bad["score"] < ok["score"]

    # the user revokes and re-enrolls
    assert verify(client, "alice", wrong(token), action="revoke").status_code == 403
    assert verify(client, "alice", token, action="revoke").status_code == 200
    assert verify(client, "alice", token).status_code == 404
    r2 = enroll(client, "alice")
    assert r2.status_code == 201 and r2.json()["key_version"] == 2
    new_token = r2.json()["key_token"]
    assert new_token != token
    assert verify(client, "alice", token).json()["match"] is False      # old key is dead
    assert verify(client, "alice", new_token).json()["match"] is True

    info = client.get("/v1/users/alice").json()
    assert info["status"] == "active" and info["key_version"] == 2 and info["consent_at"]
    assert "template" not in info
    kinds = [a["kind"] for a in info["recent_attempts"]]
    assert kinds.count("verify") == 4 and kinds.count("enroll") == 2 and kinds.count("revoke") == 2


def test_consent_required(client):
    assert enroll(client, "bob", consent=False).status_code == 400
    assert client.get("/v1/users/bob").status_code == 404


def test_double_enroll_conflicts(client):
    assert enroll(client, "bob").status_code == 201
    assert enroll(client, "bob").status_code == 409


def test_bad_inputs(client):
    assert enroll(client, "carol", b"not an image").status_code == 400
    blank = enroll(client, "carol", BLANK)
    assert blank.status_code == 422 and "blank" in blank.json()["detail"]["error"]
    assert enroll(client, "carol", TINY).status_code == 422
    assert enroll(client, "bad id!").status_code in (404, 422)
    assert verify(client, "nobody", "a" * 16).status_code == 404
    assert verify(client, "nobody", "xyz").status_code == 400
    assert client.get("/v1/users/nobody").status_code == 404


def test_lockout_after_failures(client):
    token = enroll(client, "dave").json()["key_token"]
    for _ in range(5):
        assert verify(client, "dave", wrong(token)).json()["match"] is False
    assert verify(client, "dave", token).status_code == 429
    assert verify(client, "dave", token, action="revoke").status_code == 429


def test_self_delete_erases_everything(client, tmp_path):
    token = enroll(client, "erin").json()["key_token"]
    verify(client, "erin", token)
    assert verify(client, "erin", wrong(token), action="delete").status_code == 403
    assert verify(client, "erin", token, action="delete").json()["status"] == "deleted"
    assert client.get("/v1/users/erin").status_code == 404
    con = sqlite3.connect(tmp_path / "api.db")
    assert con.execute("SELECT COUNT(*) FROM attempts WHERE user_id='erin'").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0


def test_admin_routes(client):
    enroll(client, "frank")
    assert client.get("/v1/admin/users").status_code == 401
    assert client.get("/v1/admin/users", headers={"X-API-Key": "nope"}).status_code == 401
    adm = {"X-API-Key": ADMIN}
    users = client.get("/v1/admin/users", headers=adm).json()
    assert [u["user_id"] for u in users] == ["frank"]
    assert client.get("/v1/admin/stats", headers=adm).json()["users"] == {"active": 1}
    m = client.get("/metrics", headers=adm).text
    assert "revoprint_requests_total" in m and 'route="/v1/users/{user_id}/enroll"' in m
    # lost key: admin revokes, user enrolls again
    assert client.post("/v1/admin/users/frank/revoke", headers=adm).status_code == 200
    assert enroll(client, "frank").json()["key_version"] == 2
    assert client.delete("/v1/admin/users/frank", headers=adm).status_code == 200
    assert client.delete("/v1/admin/users/frank", headers=adm).status_code == 404


def test_admin_off_without_key(make_client):
    with make_client(admin="") as c:
        assert c.get("/v1/admin/users", headers={"X-API-Key": "x"}).status_code == 404
        assert c.get("/metrics").status_code == 404


def test_api_keys_enforced(make_client):
    with make_client(api_keys=CLIENT) as c:
        assert c.get("/health").json()["auth_required"] is True
        assert c.get("/").status_code == 200                 # the page itself is public
        assert enroll(c, "gina").status_code == 401
        assert enroll(c, "gina", headers={"X-API-Key": "wrong"}).status_code == 401
        r = enroll(c, "gina", headers={"X-API-Key": CLIENT})
        assert r.status_code == 201
        token = r.json()["key_token"]
        assert verify(c, "gina", token, headers={"X-API-Key": CLIENT}).json()["match"] is True


def test_rate_limit(make_client):
    with make_client(rate=3) as c:
        codes = [verify(c, "nobody", "a" * 16).status_code for _ in range(4)]
        assert codes[:3] == [404, 404, 404] and codes[3] == 429


def test_demo_routes_off_by_default(make_client):
    with make_client(demo=False) as c:
        assert c.get("/health").json()["demo_routes"] is False
        assert c.get("/v1/demo/feed").status_code == 404
        assert c.post("/v1/demo/lab/enroll", files=img(IMG1), data={"service": "bank"}).status_code == 404


def lab_enroll(c, service, lab_id=None):
    data = {"service": service}
    if lab_id:
        data["lab_id"] = lab_id
    r = c.post("/v1/demo/lab/enroll", files=img(IMG1), data=data)
    assert r.status_code == 200, r.text
    return r.json()


def test_breach_lab_story(client):
    """The whole Breach Lab: two services, breach, three attacks, revoke, attack again."""
    bank = lab_enroll(client, "bank")
    lab = bank["lab_id"]
    gym = lab_enroll(client, "gym", lab)
    assert len(bank["template"]) == 256 and bank["key_token"] != gym["key_token"]

    dump = client.get(f"/v1/demo/lab/{lab}/dump").json()
    assert dump["keys_found"] == 0
    rows = {r["service"]: r for r in dump["rows"]}
    assert set(rows) == {"bank", "gym"} and all("key_token" not in r and "seed" not in str(r) for r in dump["rows"])
    stolen = rows["bank"]["template"]

    # attack A: same finger at two services can't be linked, unlike raw embeddings
    linked = float(np.dot(rows["bank"]["template"], rows["gym"]["template"]))
    raw = client.post("/v1/demo/raw-compare",
                      files={"image_a": ("a.png", IMG1, "image/png"),
                             "image_b": ("b.png", IMG2, "image/png")}).json()
    assert abs(linked) < 0.3 and raw["linked"] is True and raw["score"] > 0.8
    # attack B: right finger, guessed key
    assert verify(client, bank["user_id"], "0123456789abcdef").json()["match"] is False
    # attack C: replay works before the revoke
    r = client.post(f"/v1/demo/lab/{lab}/replay", json={"service": "bank", "template": stolen}).json()
    assert r["match"] is True

    assert client.post(f"/v1/demo/lab/{lab}/revoke", json={"service": "bank"}).status_code == 200
    new = lab_enroll(client, "bank", lab)
    assert new["key_version"] == 2
    assert abs(float(np.dot(stolen, new["template"]))) < 0.3
    r = client.post(f"/v1/demo/lab/{lab}/replay", json={"service": "bank", "template": stolen}).json()
    assert r["match"] is False
    assert verify(client, new["user_id"], new["key_token"]).json()["match"] is True

    feed = client.get("/v1/demo/feed").json()
    assert feed and all(f["user"].startswith("lab · ") for f in feed)


def test_lab_never_exposes_real_users(client):
    enroll(client, "realuser")
    lab = lab_enroll(client, "bank")["lab_id"]
    dump = client.get(f"/v1/demo/lab/{lab}/dump").json()
    assert [r["user_id"] for r in dump["rows"]] == [f"lab-{lab}-bank"]
    assert client.get("/v1/demo/lab/zzzzzzzz/dump").status_code == 422
    assert client.get("/v1/demo/lab/00000000/dump").status_code == 404
    assert client.post(f"/v1/demo/lab/{lab}/replay",
                       json={"service": "realuser", "template": [0.0] * 256}).status_code == 400
    feed = client.get("/v1/demo/feed").json()
    assert "realuser" not in str(feed) and any(f["user"] == "r•••" for f in feed)


def test_lab_users_expire(client):
    from api.main import app
    lab = lab_enroll(client, "bank")["lab_id"]
    store = app.state.store
    with store.connect() as con:
        con.execute("UPDATE users SET created_at = 0 WHERE user_id LIKE 'lab-%'")
    lab_enroll(client, "gym")                       # any lab enroll purges expired labs
    assert client.get(f"/v1/demo/lab/{lab}/dump").status_code == 404


def test_data_survives_restart(make_client):
    with make_client() as c:
        token = enroll(c, "hana").json()["key_token"]
    with make_client() as c:
        assert verify(c, "hana", token).json()["match"] is True


def test_migrates_first_release_db(tmp_path):
    """A database made by the first API release (no consent column) upgrades in place."""
    from api.store import MIGRATIONS, SCHEMA_VERSION, Store
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.executescript(MIGRATIONS[0])
    con.execute("INSERT INTO users (user_id, template, dim, created_at, updated_at) "
                "VALUES ('old', NULL, 256, 0, 0)")
    con.commit()
    con.close()
    s = Store(path)
    assert s.get_user("old")["consent_at"] is None
    with s.connect() as c:
        assert c.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    Store(path)                                   # second open is a no-op


def test_manage_backup_and_purge(tmp_path, monkeypatch, capsys):
    from api import manage
    from api.store import Store
    db = tmp_path / "live.db"
    monkeypatch.setenv("REVOPRINT_DB", str(db))
    s = Store(db)
    s.log("x", "verify", 0.9, True)
    with s.connect() as c:
        c.execute("UPDATE attempts SET ts = 0")
    manage.main(["backup", str(tmp_path / "b" / "copy.db")])
    assert sqlite3.connect(tmp_path / "b" / "copy.db").execute(
        "SELECT COUNT(*) FROM attempts").fetchone()[0] == 1
    manage.main(["purge", "--days", "30"])
    assert "deleted 1" in capsys.readouterr().out
