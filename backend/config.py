"""Configuration for the Vestigia Web backend."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = Path(__file__).resolve().parent


def _load_dotenv() -> None:
    env_path = REPOSITORY_ROOT / ".env"
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(env_path, override=False)


_load_dotenv()

FINGERPRINT_DIR = Path(
    os.getenv("VESTIGIA_FINGERPRINT_DIR", str(REPOSITORY_ROOT / "fingerprints"))
)
DATA_DIR = Path(os.getenv("VESTIGIA_WEB_DATA_DIR", str(BACKEND_DIR / "data")))
DATABASE_PATH = Path(
    os.getenv("VESTIGIA_WEB_DB_PATH", str(DATA_DIR / "vestigia_web.db"))
)
FRONTEND_DIST_DIR = REPOSITORY_ROOT / "frontend" / "dist"

JWT_EXPIRE_SECONDS = int(os.getenv("VESTIGIA_JWT_EXPIRE_SECONDS", str(7 * 24 * 3600)))

CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "VESTIGIA_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000",
    ).split(",")
    if origin.strip()
]

CORE_PROMPT_IDS: tuple[str, ...] = (
    "favorite_number",
    "project_success_score",
    "outdoor_trip_choice",
    "model_identity",
)

PROMPT_CATALOG_META: dict[str, dict[str, str]] = {
    "favorite_number": {
        "title": "最喜欢的数字",
        "en_title": "Favorite Number",
        "description": "在 100~200 范围内重复选择最喜欢的数字，捕捉模型的数字偏好分布。",
    },
    "project_success_score": {
        "title": "项目成功率评分",
        "en_title": "Project Success Score",
        "description": "对商业案例给出 [0, 1] 概率估分，同时捕捉估值倾向与小数格式习惯。",
    },
    "outdoor_trip_choice": {
        "title": "户外行程六选一",
        "en_title": "Outdoor Trip Choice",
        "description": "在 6 个户外方案中严格输出类别码，同时刻画偏好分布与指令遵循度。",
    },
    "model_identity": {
        "title": "底层身份归属探针",
        "en_title": "Model Identity",
        "description": "在特定人设 System Prompt 下追问底层真实模型家族，探测身份归属倾向。",
    },
}


def get_jwt_secret() -> str:
    """Return JWT signing secret from env or a persisted local random secret."""
    env_secret = os.getenv("VESTIGIA_JWT_SECRET", "").strip()
    if env_secret:
        return env_secret
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    secret_file = DATA_DIR / ".jwt_secret"
    if secret_file.is_file():
        value = secret_file.read_text(encoding="utf-8").strip()
        if value:
            return value
    generated = secrets.token_hex(32)
    secret_file.write_text(generated, encoding="utf-8")
    try:
        os.chmod(secret_file, 0o600)
    except OSError:
        pass
    return generated
