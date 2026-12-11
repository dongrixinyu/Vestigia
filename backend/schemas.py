"""Pydantic request and response schemas for the Vestigia Web API."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, EmailStr, Field, field_validator

from backend.config import CORE_PROMPT_IDS
from vestigia import available_request_param_presets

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
    sample_count: int = Field(default=10, ge=3, le=100)
    distance_type: Literal["total_variation", "jensen_shannon"] = "total_variation"
    softmax_temperature: float = Field(default=0.1, gt=0.0, le=5.0)
    prompt_ids: list[str] = Field(default_factory=lambda: list(CORE_PROMPT_IDS))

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

    @field_validator("prompt_ids")
    @classmethod
    def validate_prompt_ids(cls, value: list[str]) -> list[str]:
        deduped = list(dict.fromkeys(item.strip() for item in value if item.strip()))
        if not deduped:
            raise ValueError("至少需要选择一个探针")
        invalid = [item for item in deduped if item not in CORE_PROMPT_IDS]
        if invalid:
            raise ValueError(f"暂不支持的探针: {', '.join(invalid)}")
        return deduped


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
