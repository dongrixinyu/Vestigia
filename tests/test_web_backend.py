from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app import create_app
from vestigia import ModelFingerprint, save_fingerprint


def _make_reference_fingerprint(
    *,
    model: str,
    prompt_id: str,
    prompt: str,
    field: str,
    values: tuple[str, ...],
) -> ModelFingerprint:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    total = len(values)
    return ModelFingerprint(
        model=model,
        prompt=prompt,
        request_configuration={"system_prompt": "sys", "temperature": 1.0},
        feature_kind="parsed",
        field=field,
        values=values,
        distribution={k: v / total for k, v in counts.items()},
        stability={
            "reliable": True,
            "total_variation_distance": {"p95": 0.05},
        },
        started_at="2026-08-01T00-00-00",
        finished_at="2026-08-01T00-01-00",
    )


def _seed_reference_dir(tmp_path: Path) -> Path:
    ref_dir = tmp_path / "fingerprints"
    models = {
        "model-alpha": {
            "favorite_number": ("137",) * 8 + ("142",) * 2,
            "outdoor_trip_choice": ("forest",) * 7 + ("beach",) * 3,
        },
        "model-beta": {
            "favorite_number": ("168",) * 9 + ("123",) * 1,
            "outdoor_trip_choice": ("beach",) * 8 + ("lakeside",) * 2,
        },
    }
    for model_name, probes in models.items():
        model_dir = ref_dir / "vendor-a" / model_name
        for prompt_id, values in probes.items():
            fp = _make_reference_fingerprint(
                model=model_name,
                prompt_id=prompt_id,
                prompt=f"prompt-{prompt_id}",
                field="parsed.first_number.value"
                if prompt_id == "favorite_number"
                else "parsed.choice",
                values=values,
            )
            save_fingerprint(fp, model_dir, prompt_id=prompt_id)
    return ref_dir


def test_auth_register_login_and_me(tmp_path: Path) -> None:
    ref_dir = _seed_reference_dir(tmp_path)
    app = create_app(
        db_path=tmp_path / "test.db",
        fingerprint_dir=ref_dir,
        jwt_secret="unit-test-secret",
        serve_frontend=False,
    )
    client = TestClient(app)

    # Unauthenticated request rejected.
    assert client.get("/api/auth/me").status_code == 401

    # Register new user.
    reg = client.post(
        "/api/auth/register",
        json={
            "username": "alice",
            "email": "Alice@Example.com",
            "password": "password123",
        },
    )
    assert reg.status_code == 201
    body = reg.json()
    assert body["user"]["username"] == "alice"
    assert body["user"]["email"] == "alice@example.com"
    token = body["access_token"]

    # Duplicate email rejected.
    dup = client.post(
        "/api/auth/register",
        json={
            "username": "alice2",
            "email": "alice@example.com",
            "password": "password123",
        },
    )
    assert dup.status_code == 409

    # Login by email succeeds.
    login = client.post(
        "/api/auth/login",
        json={"identifier": "alice@example.com", "password": "password123"},
    )
    assert login.status_code == 200
    assert login.json()["user"]["username"] == "alice"

    # Wrong password fails.
    bad = client.post(
        "/api/auth/login",
        json={"identifier": "alice", "password": "wrong"},
    )
    assert bad.status_code == 401

    # Authenticated /me returns profile.
    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["username"] == "alice"


def test_online_identification_never_persists_api_key_and_isolates_users(tmp_path: Path) -> None:
    ref_dir = _seed_reference_dir(tmp_path)
    db_path = tmp_path / "test.db"
    app = create_app(
        db_path=db_path,
        fingerprint_dir=ref_dir,
        jwt_secret="unit-test-secret",
        serve_frontend=False,
    )
    client = TestClient(app)

    token_a = client.post(
        "/api/auth/register",
        json={"username": "user_a", "email": "a@example.com", "password": "password123"},
    ).json()["access_token"]
    token_b = client.post(
        "/api/auth/register",
        json={"username": "user_b", "email": "b@example.com", "password": "password123"},
    ).json()["access_token"]

    fake_secret_key = "sk-super-secret-never-store-12345"

    def fake_create_fingerprint(**kwargs):
        prompt_id = kwargs["prompt_id"]
        values = (
            ("137",) * 4 + ("142",)
            if prompt_id == "favorite_number"
            else ("forest",) * 4 + ("beach",)
        )
        return _make_reference_fingerprint(
            model=kwargs["model"],
            prompt_id=prompt_id,
            prompt=f"prompt-{prompt_id}",
            field="parsed.first_number.value"
            if prompt_id == "favorite_number"
            else "parsed.choice",
            values=values,
        )

    with patch("backend.service.create_fingerprint", side_effect=fake_create_fingerprint):
        resp = client.post(
            "/api/identifications",
            headers={"Authorization": f"Bearer {token_a}"},
            json={
                "base_url": "https://relay.example.com/v1",
                "api_key": fake_secret_key,
                "model": "mystery-model",
                "sample_count": 5,
                "prompt_ids": ["favorite_number", "outdoor_trip_choice"],
                "distance_type": "total_variation",
            },
        )
        assert resp.status_code == 202
        job_id = resp.json()["id"]

        # Poll until completed.
        final_job = None
        for _ in range(50):
            poll = client.get(
                f"/api/identifications/{job_id}",
                headers={"Authorization": f"Bearer {token_a}"},
            )
            assert poll.status_code == 200
            final_job = poll.json()
            if final_job["status"] in {"completed", "failed"}:
                break
            time.sleep(0.05)

    assert final_job is not None
    assert final_job["status"] == "completed"
    assert final_job["result"]["top_match"]["model"] == "model-alpha"
    assert "total_variation" in final_job["result"]["predictions"]
    assert "jensen_shannon" in final_job["result"]["predictions"]

    # Ensure API key was never persisted to SQLite or returned in JSON.
    assert fake_secret_key not in json.dumps(final_job)
    assert fake_secret_key.encode("utf-8") not in db_path.read_bytes()

    # User B cannot access or delete User A's job.
    assert (
        client.get(
            f"/api/identifications/{job_id}",
            headers={"Authorization": f"Bearer {token_b}"},
        ).status_code
        == 404
    )
    assert (
        client.delete(
            f"/api/identifications/{job_id}",
            headers={"Authorization": f"Bearer {token_b}"},
        ).status_code
        == 404
    )


def test_offline_identification_and_metadata(tmp_path: Path) -> None:
    ref_dir = _seed_reference_dir(tmp_path)
    app = create_app(
        db_path=tmp_path / "test.db",
        fingerprint_dir=ref_dir,
        jwt_secret="unit-test-secret",
        serve_frontend=False,
    )
    client = TestClient(app)

    meta = client.get("/api/meta")
    assert meta.status_code == 200
    assert meta.json()["reference_library"]["model_count"] == 2

    token = client.post(
        "/api/auth/register",
        json={"username": "tester", "email": "tester@example.com", "password": "password123"},
    ).json()["access_token"]

    res = client.post(
        "/api/identifications/offline",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "label": "demo-beta",
            "distance_type": "jensen_shannon",
            "observed_distributions": [
                {"prompt_id": "favorite_number", "values": ["168", "168", "168", "123"]},
                {"prompt_id": "outdoor_trip_choice", "values": ["beach", "beach", "lakeside"]},
            ],
        },
    )
    assert res.status_code == 201
    data = res.json()
    assert data["status"] == "completed"
    assert data["result"]["top_match"]["model"] == "model-beta"
