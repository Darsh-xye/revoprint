"""HTTP-level tests for the FastAPI service, run on the committed demo checkpoints."""
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "app" / "samples"
IMG1 = (SAMPLES / "synthetic_fingerA_1.png").read_bytes()
IMG2 = (SAMPLES / "synthetic_fingerA_2.png").read_bytes()

pytestmark = pytest.mark.skipif(not (ROOT / "checkpoints/demo/encoder_fp16.pt").exists(),
                                reason="demo checkpoints not present")


def make_client(tmp_path, demo=True, monkeypatch=None):
    monkeypatch.setenv("REVOPRINT_DB", str(tmp_path / "api.db"))
    monkeypatch.setenv("REVOPRINT_DEMO", "1" if demo else "0")
    from api.main import app
    return TestClient(app)


@pytest.fixture
def client(tmp_path, monkeypatch):
    with make_client(tmp_path, True, monkeypatch) as c:
        yield c


def enroll(c, uid, img=IMG1):
    return c.post(f"/users/{uid}/enroll", files={"image": ("f.png", img, "image/png")})


def verify(c, uid, token, img=IMG2):
    return c.post(f"/users/{uid}/verify", files={"image": ("f.png", img, "image/png")},
                  data={"key_token": token})


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_enroll_verify_revoke_flow(client):
    r = enroll(client, "alice")
    assert r.status_code == 201
    token = r.json()["key_token"]
    assert len(token) == 16 and r.json()["key_version"] == 1

    ok = verify(client, "alice", token).json()
    assert ok["match"] is True and ok["score"] >= ok["threshold"]

    wrong = "0" * 16 if token != "0" * 16 else "1" * 16
    bad = verify(client, "alice", wrong).json()
    assert bad["match"] is False and bad["score"] < ok["score"]

    # a breach: the attacker copies the template, then the user revokes and re-enrolls
    leaked = client.get("/demo/templates").json()["alice"]
    assert client.post("/demo/replay/alice", json={"template": leaked}).json()["match"] is True
    assert client.post("/users/alice/revoke").status_code == 200
    assert verify(client, "alice", token).status_code == 404
    r2 = enroll(client, "alice")
    assert r2.status_code == 201 and r2.json()["key_version"] == 2
    new_token = r2.json()["key_token"]
    assert new_token != token
    assert client.post("/demo/replay/alice", json={"template": leaked}).json()["match"] is False
    assert verify(client, "alice", token).json()["match"] is False      # old key is dead
    assert verify(client, "alice", new_token).json()["match"] is True

    info = client.get("/users/alice").json()
    assert info["status"] == "active" and info["key_version"] == 2
    assert "template" not in info and "key_token" not in str(info)
    kinds = [a["kind"] for a in info["recent_attempts"]]
    assert kinds.count("verify") == 4 and kinds.count("enroll") == 2
    st = client.get("/stats").json()
    assert st["users"] == {"active": 1} and st["attempts"]["verify"] == 4


def test_double_enroll_conflicts(client):
    assert enroll(client, "bob").status_code == 201
    assert enroll(client, "bob").status_code == 409


def test_bad_inputs(client):
    assert enroll(client, "carol", b"not an image").status_code == 400
    assert enroll(client, "bad id!").status_code in (404, 422)
    assert verify(client, "nobody", "a" * 16).status_code == 404
    assert verify(client, "nobody", "xyz").status_code == 400
    assert client.post("/users/nobody/revoke").status_code == 404
    assert client.get("/users/nobody").status_code == 404


def test_lockout_after_failures(client):
    enroll(client, "dave")
    for _ in range(5):
        assert verify(client, "dave", "f" * 16).json()["match"] is False
    assert verify(client, "dave", "f" * 16).status_code == 429


def test_demo_routes_off_by_default(tmp_path, monkeypatch):
    with make_client(tmp_path, False, monkeypatch) as c:
        assert c.get("/demo/templates").status_code == 404


def test_data_survives_restart(tmp_path, monkeypatch):
    with make_client(tmp_path, True, monkeypatch) as c:
        token = enroll(c, "erin").json()["key_token"]
    with make_client(tmp_path, True, monkeypatch) as c:
        assert verify(c, "erin", token).json()["match"] is True
