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


def test_custom_probes_crud_preview_and_execution(tmp_path: Path) -> None:
    ref_dir = _seed_reference_dir(tmp_path)
    app = create_app(
        db_path=tmp_path / "test.db",
        fingerprint_dir=ref_dir,
        jwt_secret="unit-test-secret",
        serve_frontend=False,
    )
    client = TestClient(app)

    token_a = client.post(
        "/api/auth/register",
        json={"username": "probe_owner", "email": "owner@example.com", "password": "password123"},
    ).json()["access_token"]
    token_b = client.post(
        "/api/auth/register",
        json={"username": "probe_other", "email": "other@example.com", "password": "password123"},
    ).json()["access_token"]
    headers_a = {"Authorization": f"Bearer {token_a}"}
    headers_b = {"Authorization": f"Bearer {token_b}"}

    # Invalid regex rejected.
    bad_regex = client.post(
        "/api/custom-probes",
        headers=headers_a,
        json={
            "title": "Bad Regex",
            "prompt": "Say something",
            "extraction_mode": "regex",
            "regex_pattern": "[unclosed",
        },
    )
    assert bad_regex.status_code == 422

    # Create a category custom probe.
    created = client.post(
        "/api/custom-probes",
        headers=headers_a,
        json={
            "title": "编程语言偏好",
            "description": "在 python/rust/go 中选一个",
            "prompt": "只输出一个你最偏爱的编程语言：python、rust 或 go",
            "extraction_mode": "exact_categories",
            "categories": ["python", "rust", "go"],
            "case_sensitive": False,
        },
    )
    assert created.status_code == 201
    probe = created.json()
    probe_id = probe["id"]
    assert probe["probe_key"] == f"custom:{probe_id}"

    # Preview parser endpoint works across modes.
    preview_cat = client.post(
        "/api/custom-probes/preview-parse",
        headers=headers_a,
        json={
            "extraction_mode": "exact_categories",
            "categories": ["python", "rust", "go"],
            "case_sensitive": False,
            "sample_response": "  Rust  ",
        },
    )
    assert preview_cat.status_code == 200
    assert preview_cat.json()["extracted_value"] == "rust"

    preview_regex = client.post(
        "/api/custom-probes/preview-parse",
        headers=headers_a,
        json={
            "extraction_mode": "regex",
            "regex_pattern": r"score:\s*(\d+)",
            "sample_response": "My score: 87 points",
        },
    )
    assert preview_regex.status_code == 200
    assert preview_regex.json()["extracted_value"] == "87"

    # Update probe.
    updated = client.put(
        f"/api/custom-probes/{probe_id}",
        headers=headers_a,
        json={
            "title": "语言偏好 v2",
            "description": "更新后的描述",
            "prompt": "只输出一个语言：python、rust 或 go",
            "extraction_mode": "exact_categories",
            "categories": ["python", "rust", "go"],
        },
    )
    assert updated.status_code == 200
    assert updated.json()["title"] == "语言偏好 v2"

    # User B cannot access or run User A's custom probe.
    assert client.delete(f"/api/custom-probes/{probe_id}", headers=headers_b).status_code == 404
    forbidden_job = client.post(
        "/api/identifications",
        headers=headers_b,
        json={
            "base_url": "https://relay.example.com/v1",
            "api_key": "sk-test",
            "model": "mystery-model",
            "prompt_ids": [],
            "custom_probe_ids": [probe_id],
        },
    )
    assert forbidden_job.status_code == 404

    # Run custom-probe-only identification job with mocked custom sampler.
    def fake_sample_custom_probe(**kwargs):
        return _make_reference_fingerprint(
            model=kwargs["model"],
            prompt_id=f"custom:{kwargs['probe']['id']}",
            prompt=kwargs["probe"]["prompt"],
            field="parsed.value",
            values=("python", "python", "rust", "python", "go"),
        )

    with patch("backend.service.sample_custom_probe", side_effect=fake_sample_custom_probe):
        resp = client.post(
            "/api/identifications",
            headers=headers_a,
            json={
                "base_url": "https://relay.example.com/v1",
                "api_key": "sk-custom-probe-secret",
                "model": "mystery-custom",
                "sample_count": 5,
                "prompt_ids": [],
                "custom_probe_ids": [probe_id],
            },
        )
        assert resp.status_code == 202
        job_id = resp.json()["id"]

        final_job = None
        for _ in range(50):
            final_job = client.get(f"/api/identifications/{job_id}", headers=headers_a).json()
            if final_job["status"] in {"completed", "failed"}:
                break
            time.sleep(0.05)

    assert final_job is not None
    assert final_job["status"] == "completed"
    assert final_job["result"] is None  # Custom-only run has no reference ranking.
    custom_dist = final_job["probe_distributions"][f"custom:{probe_id}"]
    assert custom_dist["is_custom"] is True
    assert custom_dist["title"] == "语言偏好 v2"
    assert custom_dist["distribution"]["python"] == 0.6

    # Delete probe succeeds for owner.
    assert client.delete(f"/api/custom-probes/{probe_id}", headers=headers_a).status_code == 204
    assert client.get("/api/custom-probes", headers=headers_a).json()["items"] == []


def test_request_params_override_and_relay_presets_meta(tmp_path: Path) -> None:
    ref_dir = _seed_reference_dir(tmp_path)
    app = create_app(
        db_path=tmp_path / "test.db",
        fingerprint_dir=ref_dir,
        jwt_secret="unit-test-secret",
        serve_frontend=False,
    )
    client = TestClient(app)

    meta = client.get("/api/meta").json()
    assert any(item["id"] == "custom" for item in meta["relay_presets"])
    assert any(item["id"] == "anthropic" and item["provider"] == "anthropic" for item in meta["relay_presets"])
    assert all("description" in preset for preset in meta["presets"])

    token = client.post(
        "/api/auth/register",
        json={"username": "param_user", "email": "param@example.com", "password": "password123"},
    ).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Out-of-range temperature rejected.
    bad_temp = client.post(
        "/api/identifications",
        headers=headers,
        json={
            "base_url": "https://relay.example.com/v1",
            "api_key": "sk-test",
            "model": "custom-model",
            "prompt_ids": ["favorite_number"],
            "request_params": {"temperature": 2.5},
        },
    )
    assert bad_temp.status_code == 422

    # Forbidden extra_body field rejected.
    bad_extra = client.post(
        "/api/identifications",
        headers=headers,
        json={
            "base_url": "https://relay.example.com/v1",
            "api_key": "sk-test",
            "model": "custom-model",
            "prompt_ids": ["favorite_number"],
            "request_params": {"extra_body": {"stream": True}},
        },
    )
    assert bad_extra.status_code == 422

    captured_params: list[dict] = []

    def fake_create_fingerprint(**kwargs):
        captured_params.append(dict(kwargs["request_params"]))
        return _make_reference_fingerprint(
            model=kwargs["model"],
            prompt_id=kwargs["prompt_id"],
            prompt=f"prompt-{kwargs['prompt_id']}",
            field="parsed.first_number.value",
            values=("137",) * 5,
        )

    with patch("backend.service.create_fingerprint", side_effect=fake_create_fingerprint):
        resp = client.post(
            "/api/identifications",
            headers=headers,
            json={
                "base_url": "https://small-relay.example.com/v1",
                "api_key": "sk-test",
                "model": "special-model",
                "provider": "anthropic",
                "request_param_preset": "openrouter_v1",
                "request_params": {
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "max_tokens": 256,
                    "presence_penalty": None,
                    "frequency_penalty": None,
                    "extra_body": {},
                    "extra_headers": {"X-Custom-Header": "1"},
                },
                "sample_count": 5,
                "prompt_ids": ["favorite_number"],
            },
        )
        assert resp.status_code == 202
        job = resp.json()
        assert job["provider"] == "anthropic"
        assert job["request_params"]["temperature"] == 0.7
        assert job["request_params"]["max_tokens"] == 256
        assert job["request_params"]["presence_penalty"] is None
        assert job["request_params"]["extra_headers"] == {"X-Custom-Header": "1"}

        for _ in range(50):
            poll = client.get(f"/api/identifications/{job['id']}", headers=headers).json()
            if poll["status"] in {"completed", "failed"}:
                break
            time.sleep(0.05)

    assert len(captured_params) == 1
    assert captured_params[0]["temperature"] == 0.7
    assert captured_params[0]["top_p"] == 0.9
    assert captured_params[0]["max_tokens"] == 256
    assert captured_params[0]["presence_penalty"] is None
    assert captured_params[0]["frequency_penalty"] is None
    assert captured_params[0]["extra_headers"] == {"X-Custom-Header": "1"}


def test_html_report_generation_escaping_and_isolation(tmp_path: Path) -> None:
    ref_dir = _seed_reference_dir(tmp_path)
    app = create_app(
        db_path=tmp_path / "test.db",
        fingerprint_dir=ref_dir,
        jwt_secret="unit-test-secret",
        serve_frontend=False,
    )
    client = TestClient(app)

    token_a = client.post(
        "/api/auth/register",
        json={"username": "rep_a", "email": "repa@example.com", "password": "password123"},
    ).json()["access_token"]
    token_b = client.post(
        "/api/auth/register",
        json={"username": "rep_b", "email": "repb@example.com", "password": "password123"},
    ).json()["access_token"]
    headers_a = {"Authorization": f"Bearer {token_a}"}
    headers_b = {"Authorization": f"Bearer {token_b}"}

    job = client.post(
        "/api/identifications/offline",
        headers=headers_a,
        json={
            "label": '<script>alert("xss")</script>',
            "distance_type": "total_variation",
            "observed_distributions": [
                {"prompt_id": "favorite_number", "values": ["168", "168", "168", "123"]},
                {"prompt_id": "outdoor_trip_choice", "values": ["beach", "beach", "lakeside"]},
            ],
        },
    ).json()

    # Inline HTML report renders cleanly and escapes untrusted HTML.
    report = client.get(f"/api/identifications/{job['id']}/report.html", headers=headers_a)
    assert report.status_code == 200
    assert "text/html" in report.headers["content-type"]
    body = report.text
    assert "<!doctype html>" in body
    assert "model-beta" in body
    assert "TVD 视角" in body
    assert "JSD 视角" in body
    assert "<script>alert" not in body
    assert "&lt;script&gt;alert" in body

    # Download query sets attachment disposition.
    dl = client.get(
        f"/api/identifications/{job['id']}/report.html?download=true",
        headers=headers_a,
    )
    assert dl.status_code == 200
    assert "attachment;" in dl.headers.get("content-disposition", "")

    # Another user cannot fetch the report.
    assert client.get(f"/api/identifications/{job['id']}/report.html", headers=headers_b).status_code == 404



