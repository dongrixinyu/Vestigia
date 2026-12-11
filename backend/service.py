"""Background fingerprint sampling and model identification services."""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from loguru import logger

from backend.config import CORE_PROMPT_IDS, FINGERPRINT_DIR, PROMPT_CATALOG_META
from backend.db import Database, utc_now_iso
from vestigia import (
    DEFAULT_PROMPTS,
    available_request_param_presets,
    create_fingerprint,
    get_request_params,
    predict_distribution,
)

_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="vestigia-web")


def inspect_reference_library(fingerprint_dir: Path = FINGERPRINT_DIR) -> dict[str, Any]:
    """Summarize all saved reference fingerprints available for prediction."""
    if not fingerprint_dir.is_dir():
        return {
            "directory": str(fingerprint_dir),
            "available": False,
            "file_count": 0,
            "model_count": 0,
            "models": [],
            "vendors": [],
            "prompt_ids": [],
        }

    models_map: dict[str, dict[str, Any]] = {}
    vendors: set[str] = set()
    prompt_ids: set[str] = set()
    file_count = 0

    for path in sorted(fingerprint_dir.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        model = payload.get("model")
        prompt_id = payload.get("prompt_id")
        if not isinstance(model, str) or not isinstance(prompt_id, str):
            continue
        file_count += 1
        rel_parts = path.relative_to(fingerprint_dir).parts
        vendor = rel_parts[0] if len(rel_parts) >= 2 else "default"
        vendors.add(vendor)
        prompt_ids.add(prompt_id)

        entry = models_map.setdefault(
            model,
            {"model": model, "vendors": set(), "prompt_ids": set(), "file_count": 0},
        )
        entry["vendors"].add(vendor)
        entry["prompt_ids"].add(prompt_id)
        entry["file_count"] += 1

    models = [
        {
            "model": item["model"],
            "vendors": sorted(item["vendors"]),
            "prompt_ids": sorted(item["prompt_ids"]),
            "file_count": item["file_count"],
        }
        for item in sorted(models_map.values(), key=lambda x: x["model"].lower())
    ]

    return {
        "directory": str(fingerprint_dir),
        "available": file_count > 0,
        "file_count": file_count,
        "model_count": len(models),
        "models": models,
        "vendors": sorted(vendors),
        "prompt_ids": sorted(prompt_ids),
    }


def get_catalog_metadata(fingerprint_dir: Path = FINGERPRINT_DIR) -> dict[str, Any]:
    """Return probes, presets, and reference library overview for the UI."""
    templates = {template.id: template for template in DEFAULT_PROMPTS}
    probes = []
    for prompt_id in CORE_PROMPT_IDS:
        template = templates.get(prompt_id)
        meta = PROMPT_CATALOG_META.get(prompt_id, {})
        probes.append(
            {
                "id": prompt_id,
                "category": template.category if template else "unknown",
                "title": meta.get("title", prompt_id),
                "en_title": meta.get("en_title", prompt_id),
                "description": meta.get("description", ""),
                "field": template.field if template else "parsed",
            }
        )

    presets = []
    for preset_name in available_request_param_presets():
        presets.append(
            {
                "name": preset_name,
                "params": get_request_params(preset_name),
            }
        )

    return {
        "probes": probes,
        "presets": presets,
        "distance_types": [
            {
                "id": "total_variation",
                "title": "Total Variation Distance (TVD)",
                "description": "衡量概率频率的绝对偏差总量，直观稳健。",
            },
            {
                "id": "jensen_shannon",
                "title": "Jensen-Shannon Distance (JSD)",
                "description": "基于信息散度，对低频/独有类别更敏感。",
            },
        ],
        "reference_library": inspect_reference_library(fingerprint_dir),
    }


def _sanitize_error(exc: Exception, api_key: str) -> str:
    """Remove any accidental occurrence of the caller's API key from error text."""
    text = str(exc) or exc.__class__.__name__
    if api_key and api_key in text:
        text = text.replace(api_key, "***")
    return text


def _build_dual_prediction(
    observed_distributions: list[dict[str, Any]],
    *,
    fingerprint_dir: Path,
    primary_distance_type: str,
    softmax_temperature: float,
) -> dict[str, Any]:
    """Run prediction under both TVD and JSD so users can compare rankings."""
    predictions: dict[str, Any] = {}
    for metric in ("total_variation", "jensen_shannon"):
        identification = predict_distribution(
            observed_distributions,
            fingerprint_dir,
            distance_type=metric,
            softmax_temperature=softmax_temperature,
        )
        predictions[metric] = _serialize_identification(identification, fingerprint_dir)

    primary = predictions[primary_distance_type]
    top_match = primary["matches"][0] if primary["matches"] else None
    return {
        "primary_distance_type": primary_distance_type,
        "softmax_temperature": softmax_temperature,
        "top_match": top_match,
        "predictions": predictions,
    }


def _serialize_identification(identification: Any, fingerprint_dir: Path) -> dict[str, Any]:
    matches = []
    for rank, match in enumerate(identification.matches, start=1):
        feature_matches = []
        for feature in match.feature_matches:
            try:
                rel_path = str(feature.fingerprint_path.relative_to(fingerprint_dir))
            except ValueError:
                rel_path = feature.fingerprint_path.name
            feature_matches.append(
                {
                    "prompt_id": feature.prompt_id,
                    "params_hash": feature.params_hash,
                    "distance_type": feature.distance_type,
                    "distance": round(feature.distance, 6),
                    "fingerprint_path": rel_path,
                }
            )
        matches.append(
            {
                "rank": rank,
                "model": match.model,
                "distance_type": match.distance_type,
                "distance": round(match.distance, 6),
                "probability": round(match.probability, 6),
                "feature_matches": feature_matches,
            }
        )
    return {
        "distance_type": identification.distance_type,
        "softmax_temperature": identification.softmax_temperature,
        "matches": matches,
    }


def submit_online_identification_job(
    *,
    db: Database,
    job_id: str,
    base_url: str,
    api_key: str,
    model: str,
    provider: str,
    endpoint: str | None,
    request_param_preset: str,
    sample_count: int,
    distance_type: str,
    softmax_temperature: float,
    prompt_ids: list[str],
    fingerprint_dir: Path = FINGERPRINT_DIR,
) -> None:
    """Schedule an online sampling + identification job in the background pool.

    The caller's ``api_key`` exists only in memory for this worker invocation
    and is never persisted to SQLite or logged.
    """
    _EXECUTOR.submit(
        run_online_identification_job,
        db=db,
        job_id=job_id,
        base_url=base_url,
        api_key=api_key,
        model=model,
        provider=provider,
        endpoint=endpoint,
        request_param_preset=request_param_preset,
        sample_count=sample_count,
        distance_type=distance_type,
        softmax_temperature=softmax_temperature,
        prompt_ids=prompt_ids,
        fingerprint_dir=fingerprint_dir,
    )


def run_online_identification_job(
    *,
    db: Database,
    job_id: str,
    base_url: str,
    api_key: str,
    model: str,
    provider: str,
    endpoint: str | None,
    request_param_preset: str,
    sample_count: int,
    distance_type: str,
    softmax_temperature: float,
    prompt_ids: list[str],
    fingerprint_dir: Path = FINGERPRINT_DIR,
) -> None:
    """Execute each probe sequentially, updating job progress in SQLite."""
    total_steps = len(prompt_ids) + 1
    db.update_job(
        job_id,
        status="running",
        started_at=utc_now_iso(),
        progress_current=0,
        progress_total=total_steps,
        current_stage="正在初始化探针采样...",
    )

    observed_distributions: list[dict[str, Any]] = []
    probe_distributions: dict[str, Any] = {}

    try:
        for index, prompt_id in enumerate(prompt_ids, start=1):
            meta = PROMPT_CATALOG_META.get(prompt_id, {})
            label = meta.get("title", prompt_id)
            db.update_job(
                job_id,
                progress_current=index - 1,
                current_stage=f"正在采样探针 {label} ({prompt_id}) [{index}/{len(prompt_ids)}]，共 {sample_count} 次请求...",
            )

            fingerprint = create_fingerprint(
                base_url=base_url,
                api_key=api_key,
                model=model,
                provider=provider,
                endpoint=endpoint,
                prompt_id=prompt_id,
                variant_index=0,
                count=sample_count,
                request_params=get_request_params(request_param_preset),
            )

            observed_distributions.append(
                {
                    "prompt_id": prompt_id,
                    "params_hash": "",
                    "values": list(fingerprint.values),
                }
            )
            probe_distributions[prompt_id] = {
                "sample_count": len(fingerprint.values),
                "distribution": dict(fingerprint.distribution),
                "stability": {
                    "reliable": bool(fingerprint.stability.get("reliable", False)),
                    "tv_p95": round(
                        float(
                            fingerprint.stability.get("total_variation_distance", {}).get(
                                "p95", 0.0
                            )
                        ),
                        4,
                    ),
                },
                "values": list(fingerprint.values),
            }
            db.update_job(
                job_id,
                progress_current=index,
                probe_distributions=probe_distributions,
            )

        db.update_job(
            job_id,
            current_stage="采样完成，正在与参考指纹库比对并计算模型概率...",
        )
        result = _build_dual_prediction(
            observed_distributions,
            fingerprint_dir=fingerprint_dir,
            primary_distance_type=distance_type,
            softmax_temperature=softmax_temperature,
        )
        db.update_job(
            job_id,
            status="completed",
            progress_current=total_steps,
            current_stage="检测完成",
            probe_distributions=probe_distributions,
            result=result,
            finished_at=utc_now_iso(),
        )
    except Exception as exc:
        safe_message = _sanitize_error(exc, api_key)
        logger.error("Identification job {} failed: {}", job_id, safe_message)
        db.update_job(
            job_id,
            status="failed",
            current_stage="检测失败",
            error_message=safe_message,
            finished_at=utc_now_iso(),
        )


def run_offline_identification(
    *,
    db: Database,
    job_id: str,
    user_id: int,
    label: str,
    observed_items: list[dict[str, Any]],
    distance_type: str,
    softmax_temperature: float,
    fingerprint_dir: Path = FINGERPRINT_DIR,
) -> dict[str, Any]:
    """Run synchronous offline prediction from user-supplied probe values."""
    prompt_ids = [item["prompt_id"] for item in observed_items]
    probe_distributions: dict[str, Any] = {}
    for item in observed_items:
        values = item["values"]
        counts = Counter(values)
        total = len(values)
        probe_distributions[item["prompt_id"]] = {
            "sample_count": total,
            "distribution": {key: count / total for key, count in counts.items()},
            "stability": None,
            "values": list(values),
        }

    result = _build_dual_prediction(
        observed_items,
        fingerprint_dir=fingerprint_dir,
        primary_distance_type=distance_type,
        softmax_temperature=softmax_temperature,
    )

    now = utc_now_iso()
    db.create_job(
        job_id=job_id,
        user_id=user_id,
        mode="offline",
        status="completed",
        progress_total=len(prompt_ids),
        current_stage="离线比对完成",
        base_url="offline://manual-input",
        provider="offline",
        model_name=label,
        request_param_preset="offline",
        sample_count=max((len(item["values"]) for item in observed_items), default=0),
        distance_type=distance_type,
        softmax_temperature=softmax_temperature,
        prompt_ids=prompt_ids,
    )
    db.update_job(
        job_id,
        progress_current=len(prompt_ids),
        probe_distributions=probe_distributions,
        result=result,
        started_at=now,
        finished_at=now,
    )
    job = db.get_job(job_id=job_id, user_id=user_id)
    assert job is not None
    return job
