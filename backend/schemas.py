"""Pydantic request and response schemas for the Vestigia Web API."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator

from backend.config import CORE_PROMPT_IDS
from backend.custom_probes import ExtractionMode, validate_custom_probe_extraction
from vestigia import available_request_param_presets

_ALLOWED_REQUEST_PARAM_KEYS = frozenset(
    {
        "temperature",
        "max_tokens",
        "top_p",
        "top_k",
        "presence_penalty",
        "frequency_penalty",
        "timeout",
        "extra_body",
        "extra_headers",
    }
)

_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    email: EmailStr
    password: str = Field(..., min_length=6, max_length=128)

    @field_validator("username")
    @classmethod
    def validate_username(cls, value: str) -> str:
        cleaned = value.strip()
        if not _USERNAME_RE.match(cleaned):
            raise ValueError("用户名需为 3~32 位字母、数字、下划线、点或中划线")
        return cleaned

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: EmailStr) -> str:
        return str(value).strip().lower()


class LoginRequest(BaseModel):
    identifier: str = Field(..., min_length=1, max_length=128, description="用户名或邮箱")
    password: str = Field(..., min_length=1, max_length=128)

    @field_validator("identifier")
    @classmethod
    def clean_identifier(cls, value: str) -> str:
        return value.strip()


class UserResponse(BaseModel):
    id: int
    username: str
    email: str
    created_at: str


class AuthResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    user: UserResponse


class OnlineIdentificationRequest(BaseModel):
    base_url: str = Field(..., min_length=1, max_length=512)
    api_key: str = Field(..., min_length=1, max_length=1024)
    model: str = Field(..., min_length=1, max_length=255)
    provider: Literal["openai_compatible", "anthropic"] = "openai_compatible"
    endpoint: str | None = Field(default=None, max_length=512)
    request_param_preset: str = "standard_v1"
    request_params: dict[str, Any] | None = None
    sample_count: int = Field(default=10, ge=3, le=100)
    distance_type: Literal["total_variation", "jensen_shannon"] = "total_variation"
    softmax_temperature: float = Field(default=0.1, gt=0.0, le=5.0)
    prompt_ids: list[str] = Field(default_factory=lambda: list(CORE_PROMPT_IDS))
    custom_probe_ids: list[int] = Field(default_factory=list)

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("Base URL 必须以 http:// 或 https:// 开头")
        return cleaned

    @field_validator("api_key", "model")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("字段不能为空")
        return cleaned

    @field_validator("endpoint")
    @classmethod
    def validate_endpoint(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("Endpoint 必须以 http:// 或 https:// 开头")
        return cleaned

    @field_validator("request_param_preset")
    @classmethod
    def validate_preset(cls, value: str) -> str:
        supported = available_request_param_presets()
        if value not in supported:
            raise ValueError(f"不支持的参数预设 {value!r}，可选: {', '.join(supported)}")
        return value

    @field_validator("request_params")
    @classmethod
    def validate_request_params(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        unknown = set(value.keys()) - _ALLOWED_REQUEST_PARAM_KEYS
        if unknown:
            raise ValueError(f"不支持的请求参数字段: {', '.join(sorted(unknown))}")
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            if key == "temperature":
                if item is not None:
                    num = float(item)
                    if not 0.0 <= num <= 2.0:
                        raise ValueError("temperature 需在 0 到 2 之间")
                    cleaned[key] = num
                else:
                    cleaned[key] = None
            elif key == "top_p":
                if item is not None:
                    num = float(item)
                    if not 0.0 <= num <= 1.0:
                        raise ValueError("top_p 需在 0 到 1 之间")
                    cleaned[key] = num
                else:
                    cleaned[key] = None
            elif key == "max_tokens":
                if item is not None:
                    num = int(item)
                    if num <= 0:
                        raise ValueError("max_tokens 必须大于 0")
                    cleaned[key] = num
                else:
                    cleaned[key] = None
            elif key == "top_k":
                if item is not None:
                    num = int(item)
                    if num < 0:
                        raise ValueError("top_k 不能小于 0")
                    cleaned[key] = num
                else:
                    cleaned[key] = None
            elif key in {"presence_penalty", "frequency_penalty"}:
                if item is not None:
                    num = float(item)
                    if not -2.0 <= num <= 2.0:
                        raise ValueError(f"{key} 需在 -2 到 2 之间")
                    cleaned[key] = num
                else:
                    cleaned[key] = None
            elif key == "timeout":
                if item is not None:
                    num = float(item)
                    if num <= 0:
                        raise ValueError("timeout 必须大于 0")
                    cleaned[key] = num
            elif key == "extra_body":
                if item is None:
                    cleaned[key] = {}
                elif not isinstance(item, dict):
                    raise ValueError("extra_body 必须是 JSON 对象")
                else:
                    forbidden = {"n", "stream"} & set(item.keys())
                    if forbidden:
                        raise ValueError(
                            f"extra_body 不允许设置 {', '.join(sorted(forbidden))}"
                        )
                    cleaned[key] = dict(item)
            elif key == "extra_headers":
                if item is None:
                    cleaned[key] = {}
                elif not isinstance(item, dict) or not all(
                    isinstance(k, str) and isinstance(v, str) for k, v in item.items()
                ):
                    raise ValueError("extra_headers 必须是键值均为字符串的 JSON 对象")
                else:
                    cleaned[key] = dict(item)
        return cleaned

    @field_validator("prompt_ids")
    @classmethod
    def validate_prompt_ids(cls, value: list[str]) -> list[str]:
        deduped = list(dict.fromkeys(item.strip() for item in value if item.strip()))
        invalid = [item for item in deduped if item not in CORE_PROMPT_IDS]
        if invalid:
            raise ValueError(f"暂不支持的探针: {', '.join(invalid)}")
        return deduped

    @field_validator("custom_probe_ids")
    @classmethod
    def validate_custom_probe_ids(cls, value: list[int]) -> list[int]:
        deduped = list(dict.fromkeys(int(item) for item in value))
        if any(item <= 0 for item in deduped):
            raise ValueError("自定义探针 ID 必须为正整数")
        return deduped

    @model_validator(mode="after")
    def validate_at_least_one_probe(self) -> OnlineIdentificationRequest:
        if not self.prompt_ids and not self.custom_probe_ids:
            raise ValueError("至少需要选择一个内置探针或自定义探针")
        return self


class CustomProbeRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=64)
    description: str = Field(default="", max_length=256)
    prompt: str = Field(..., min_length=1, max_length=4000)
    system_prompt: str | None = Field(default=None, max_length=2000)
    extraction_mode: ExtractionMode = "exact_categories"
    categories: list[str] = Field(default_factory=list)
    regex_pattern: str | None = Field(default=None, max_length=512)
    case_sensitive: bool = False
    length_field: Literal["content", "reasoning_content"] = "content"

    @field_validator("title", "prompt")
    @classmethod
    def strip_required(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("字段不能为空")
        return cleaned

    @field_validator("description")
    @classmethod
    def strip_description(cls, value: str) -> str:
        return value.strip()

    @field_validator("system_prompt", "regex_pattern")
    @classmethod
    def normalize_optional(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned if cleaned else None

    @field_validator("categories")
    @classmethod
    def normalize_categories(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(item.strip() for item in value if item.strip()))

    @model_validator(mode="after")
    def validate_extraction(self) -> CustomProbeRequest:
        validate_custom_probe_extraction(
            extraction_mode=self.extraction_mode,
            categories=self.categories,
            regex_pattern=self.regex_pattern,
            length_field=self.length_field,
        )
        return self


class CustomProbePreviewRequest(BaseModel):
    extraction_mode: ExtractionMode
    categories: list[str] = Field(default_factory=list)
    regex_pattern: str | None = None
    case_sensitive: bool = False
    length_field: Literal["content", "reasoning_content"] = "content"
    sample_response: str = Field(..., min_length=1, max_length=8000)

    @model_validator(mode="after")
    def validate_extraction(self) -> CustomProbePreviewRequest:
        cleaned_categories = list(dict.fromkeys(item.strip() for item in self.categories if item.strip()))
        self.categories = cleaned_categories
        validate_custom_probe_extraction(
            extraction_mode=self.extraction_mode,
            categories=self.categories,
            regex_pattern=self.regex_pattern,
            length_field=self.length_field,
        )
        return self


class OfflineObservedItem(BaseModel):
    prompt_id: str
    params_hash: str = ""
    values: list[str] = Field(..., min_length=1)

    @field_validator("prompt_id")
    @classmethod
    def validate_prompt_id(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned not in CORE_PROMPT_IDS:
            raise ValueError(f"不支持的探针: {cleaned}")
        return cleaned

    @field_validator("values")
    @classmethod
    def validate_values(cls, values: list[str]) -> list[str]:
        cleaned = [str(v).strip() for v in values if str(v).strip()]
        if not cleaned:
            raise ValueError("每个探针至少需要提供 1 个观测值")
        return cleaned


class OfflineIdentificationRequest(BaseModel):
    label: str = Field(default="离线观测样本", max_length=128)
    distance_type: Literal["total_variation", "jensen_shannon"] = "total_variation"
    softmax_temperature: float = Field(default=0.1, gt=0.0, le=5.0)
    observed_distributions: list[OfflineObservedItem] = Field(..., min_length=1)
