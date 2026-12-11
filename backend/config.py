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

PRESET_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "standard_v1": {
        "title": "标准实验预设 (standard_v1)",
        "description": "temperature=1, top_p=1, 开启低强度 reasoning；适用于 DeepSeek / 豆包 / Qwen / GLM 等。",
    },
    "openrouter_v1": {
        "title": "通用中转预设 (openrouter_v1)",
        "description": "清空 extra_body（不发送 reasoning 字段）并附带关闭缓存请求头，适合多数第三方中转站。",
    },
    "kimi_v1": {
        "title": "Kimi 兼容预设 (kimi_v1)",
        "description": "在 standard_v1 基础上固定 top_p=0.95，适配 Kimi / Moonshot 参数范围要求。",
    },
    "low_variance_v1": {
        "title": "低随机性预设 (low_variance_v1)",
        "description": "将 temperature 降为 0.1，减少生成随机波动，用于低方差对照实验。",
    },
}

RELAY_PRESETS: tuple[dict[str, str], ...] = (
    {
        "id": "custom",
        "name": "自定义 / 小众中转站",
        "base_url": "",
        "provider": "openai_compatible",
        "recommended_preset": "openrouter_v1",
        "note": "手动填写任意中转站或私有部署的 Base URL 与协议类型",
    },
    {
        "id": "openrouter",
        "name": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "provider": "openai_compatible",
        "recommended_preset": "openrouter_v1",
        "note": "OpenAI 兼容接口，默认关闭缓存并省略私有 reasoning 字段",
    },
    {
        "id": "openai",
        "name": "OpenAI 官方",
        "base_url": "https://api.openai.com/v1",
        "provider": "openai_compatible",
        "recommended_preset": "openrouter_v1",
        "note": "标准 OpenAI Chat Completions 接口",
    },
    {
        "id": "anthropic",
        "name": "Anthropic 官方",
        "base_url": "https://api.anthropic.com",
        "provider": "anthropic",
        "recommended_preset": "openrouter_v1",
        "note": "Anthropic 原生协议（注意部分模型 temperature 范围为 0~1 且常需 max_tokens）",
    },
    {
        "id": "deepseek",
        "name": "DeepSeek 官方",
        "base_url": "https://api.deepseek.com",
        "provider": "openai_compatible",
        "recommended_preset": "standard_v1",
        "note": "DeepSeek 官方兼容接口",
    },
    {
        "id": "doubao",
        "name": "火山方舟 (Doubao)",
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "provider": "openai_compatible",
        "recommended_preset": "standard_v1",
        "note": "字节火山引擎方舟 API v3",
    },
    {
        "id": "qwen",
        "name": "通义千问 (DashScope)",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "provider": "openai_compatible",
        "recommended_preset": "standard_v1",
        "note": "阿里云百炼 OpenAI 兼容模式",
    },
    {
        "id": "kimi",
        "name": "Moonshot (Kimi)",
        "base_url": "https://api.moonshot.cn/v1",
        "provider": "openai_compatible",
        "recommended_preset": "kimi_v1",
        "note": "Kimi 官方接口，推荐 top_p=0.95",
    },
    {
        "id": "glm",
        "name": "智谱 AI (GLM)",
        "base_url": "https://api.z.ai/api/paas/v4/",
        "provider": "openai_compatible",
        "recommended_preset": "standard_v1",
        "note": "智谱 BigModel / Z.AI 接口",
    },
)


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
