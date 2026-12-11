"""
Collect and save fingerprints for multiple model endpoints.

Each endpoint/model/prompt combination is sampled independently and saved under
the repository-level ``fingerprints`` directory.

Put real API keys in ``.env`` (see ``.env.example``) or export them as
environment variables, then run from the repository root::

    python examples/get_fingerprint.py
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from vestigia import create_fingerprint, get_request_params, save_fingerprint

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
FINGERPRINT_DIRECTORY = REPOSITORY_ROOT / "fingerprints"

# Number of actual model calls for every endpoint/model/prompt combination.
SAMPLE_COUNT = 50

# Every prompt_id to collect.
PROMPT_IDS = [
    "favorite_number",
    "project_success_score",
    "outdoor_trip_choice",
    "model_identity",
]


def load_dotenv_file(env_path: Path = REPOSITORY_ROOT / ".env") -> None:
    """Load key=value pairs from ``.env`` without overwriting existing env vars."""
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, value)
    else:
        load_dotenv(env_path, override=False)


def require_env(name: str) -> str:
    """Return a non-empty environment variable or raise a clear setup error."""
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(
            f"environment variable {name!r} is not set; add it to .env or export it before running"
        )
    return value


def safe_path_component(value: str) -> str:
    """Convert endpoint/model identifiers to safe directory names."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value)


# Add one item for each direct provider or relay.
#
# Each endpoint reads its credential from ``api_key_env`` (stored in ``.env``
# or the process environment; never hardcode API keys here). ``provider``
# controls only the endpoint wire protocol; a relay serving an Anthropic,
# DeepSeek, Kimi, or other model through OpenAI-compatible APIs must still use
# provider="openai_compatible".
MODEL_ENDPOINTS: list[dict[str, Any]] = [
    {
        "name": "step-vistara",
        "base_url": "https://step.vistara.work/v1",
        "api_key_env": "STEP_VISTARA_API_KEY",
        "provider": "openai_compatible",
        "models": [
            {
                "model": "claude-opus-4-8",
                "request_params": get_request_params("openrouter_v1"),
            },
            # {
            #     "model": "deepseek-v4-flash",
            #     "request_params": get_request_params(),
            # },
        ],
    },
    # {
    #     "name": "deepseek-direct",
    #     "base_url": "https://api.deepseek.com",
    #     "api_key_env": "DEEPSEEK_API_KEY",
    #     "provider": "openai_compatible",
    #     "models": [
    #         {
    #             "model": "deepseek-v4-pro",
    #             "request_params": get_request_params(),
    #         },
    #         {
    #             "model": "deepseek-v4-flash",
    #             "request_params": get_request_params(),
    #         },
    #     ],
    # },
    # {
    #     "name": "doubao-direct",
    #     "base_url": "https://ark.cn-beijing.volces.com/api/v3",
    #     "api_key_env": "DOUBAO_API_KEY",
    #     "provider": "openai_compatible",
    #     "models": [
    #         {
    #             "model": "doubao-seed-2-0-lite-260215",
    #             "request_params": get_request_params(),
    #         },
    #         {
    #             "model": "doubao-seed-2-1-pro-260628",
    #             "request_params": get_request_params(),
    #         },
    #         {
    #             "model": "doubao-seed-evolving",
    #             "request_params": get_request_params(),
    #         },
    #         {
    #             "model": "doubao-seed-2-1-turbo-260628",
    #             "request_params": get_request_params(),
    #         },
    #     ],
    # },
    # {
    #     "name": "kimi-direct",
    #     "base_url": "https://api.moonshot.cn/v1",
    #     "api_key_env": "KIMI_API_KEY",
    #     "provider": "openai_compatible",
    #     "models": [
    #         {
    #             "model": "kimi-k2.5",
    #             "request_params": get_request_params("kimi_v1"),
    #         },
    #         {
    #             "model": "kimi-k2.6",
    #             "request_params": get_request_params("kimi_v1"),
    #         },
    #         {
    #             "model": "kimi-k2.7-code",
    #             "request_params": get_request_params("kimi_v1"),
    #         },
    #     ],
    # },
    # {
    #     "name": "qwen-direct",
    #     "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    #     "api_key_env": "QWEN_API_KEY",
    #     "provider": "openai_compatible",
    #     "models": [
    #         {
    #             "model": "qwen3.7-max",
    #             "request_params": get_request_params(),
    #         },
    #         {
    #             "model": "qwen3.7-plus",
    #             "request_params": get_request_params(),
    #         },
    #         {
    #             "model": "qwen3.7-flash",
    #             "request_params": get_request_params(),
    #         },
    #         {
    #             "model": "qwen3.6-flash-2026-04-16",
    #             "request_params": get_request_params(),
    #         },
    #     ],
    # },
    # {
    #     "name": "glm-direct",
    #     "base_url": "https://api.z.ai/api/paas/v4/",
    #     "api_key_env": "GLM_API_KEY",
    #     "provider": "openai_compatible",
    #     "models": [
    #         # Available options: glm-5.2, glm-5.1, glm-5-turbo, glm-5, glm-4.7, glm-4.7-flash,
    #         # glm-4.7-flashx, glm-4.6, glm-4.5-air, glm-4.5-airx, glm-4.5-flash,
    #         # glm-4-flash-250414, glm-4-flashx-250414
    #         {
    #             "model": "glm-5.2",
    #             "request_params": get_request_params(),
    #         },
    #         {
    #             "model": "glm-5.1",
    #             "request_params": get_request_params(),
    #         },
    #         {
    #             "model": "glm-5",
    #             "request_params": get_request_params(),
    #         },
    #     ],
    # },
    # {
    #     "name": "mimo-direct",
    #     "base_url": "https://api.xiaomimimo.com/v1",
    #     "api_key_env": "MIMO_API_KEY",
    #     "provider": "openai_compatible",
    #     "models": [
    #         {
    #             "model": "mimo-v2.5-pro",
    #             "request_params": get_request_params(),
    #         },
    #         {
    #             "model": "mimo-v2.5",
    #             "request_params": get_request_params(),
    #         },
    #     ],
    # },
    # {
    #     "name": "minimax-direct",
    #     "base_url": "https://api.minimaxi.com/v1",
    #     "api_key_env": "MINIMAX_API_KEY",
    #     "provider": "openai_compatible",
    #     "models": [
    #         {
    #             "model": "MiniMax-M3",
    #             "request_params": get_request_params(),
    #         },
    #         {
    #             "model": "MiniMax-M2.7",
    #             "request_params": get_request_params(),
    #         },
    #         {
    #             "model": "MiniMax-M2.7-highspeed",
    #             "request_params": get_request_params(),
    #         },
    #     ],
    # },
]


def main() -> None:
    load_dotenv_file()

    for endpoint in MODEL_ENDPOINTS:
        endpoint_name = str(endpoint["name"])
        provider = str(endpoint.get("provider", "openai_compatible"))
        api_key = require_env(str(endpoint["api_key_env"]))

        for model_config in endpoint["models"]:
            model_name = str(model_config["model"])

            # Put each endpoint/model combination in a separate directory.
            # Prompt-specific filenames are then produced by save_fingerprint.
            output_directory = (
                FINGERPRINT_DIRECTORY
                / safe_path_component(endpoint_name)
                / safe_path_component(model_name)
            )
            output_directory.mkdir(parents=True, exist_ok=True)

            for prompt_id in PROMPT_IDS:
                print(
                    "\nCollecting distribution:"
                    f" endpoint={endpoint_name}"
                    f" model={model_name}"
                    f" prompt_id={prompt_id}"
                )

                fingerprint = create_fingerprint(
                    base_url=str(endpoint["base_url"]),
                    api_key=api_key,
                    model=model_name,
                    provider=provider,
                    endpoint=endpoint.get("endpoint"),
                    prompt_id=prompt_id,
                    variant_index=0,
                    count=SAMPLE_COUNT,
                    request_params=model_config.get("request_params"),
                )

                fingerprint_path = save_fingerprint(
                    fingerprint,
                    output_directory,
                    prompt_id=prompt_id,
                )

                print(f"Saved: {fingerprint_path}")
                print(
                    json.dumps(
                        fingerprint.distribution,
                        ensure_ascii=False,
                        indent=2,
                    )
                )


if __name__ == "__main__":
    main()
