"""FastAPI application for the Vestigia LLM Fingerprint Detector web service."""

from __future__ import annotations

import sqlite3
import uuid
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles

from backend.auth import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from backend.config import CORS_ORIGINS, DATABASE_PATH, FINGERPRINT_DIR, FRONTEND_DIST_DIR
from backend.db import Database
from backend.schemas import (
    AuthResponse,
    LoginRequest,
    OfflineIdentificationRequest,
    OnlineIdentificationRequest,
    RegisterRequest,
    UserResponse,
)
from backend.service import (
    get_catalog_metadata,
    inspect_reference_library,
    run_offline_identification,
    submit_online_identification_job,
)

_BEARER = HTTPBearer(auto_error=False)


def create_app(
    *,
    db_path: Path = DATABASE_PATH,
    fingerprint_dir: Path = FINGERPRINT_DIR,
    jwt_secret: str | None = None,
    serve_frontend: bool = True,
) -> FastAPI:
    """Create a configured FastAPI app (also clean for isolated unit tests)."""
    db = Database(db_path)

    app = FastAPI(
        title="Vestigia Web API",
        description="LLM behavioral fingerprint detection and provenance API",
        version="0.1.0",
    )
    app.state.db = db
    app.state.fingerprint_dir = fingerprint_dir
    app.state.jwt_secret = jwt_secret

    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_current_user(
        credentials: HTTPAuthorizationCredentials | None = Depends(_BEARER),
    ) -> dict[str, Any]:
        if credentials is None or credentials.scheme.lower() != "bearer":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="请先登录",
            )
        try:
            payload = decode_access_token(credentials.credentials, secret=app.state.jwt_secret)
            user_id = int(payload["sub"])
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="登录凭证无效或已过期，请重新登录",
            ) from exc
        user = db.get_user_by_id(user_id)
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="用户不存在或已被移除",
            )
        return user

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "reference_library": inspect_reference_library(app.state.fingerprint_dir),
        }

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        return get_catalog_metadata(app.state.fingerprint_dir)

    @app.post("/api/auth/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
    def register(payload: RegisterRequest) -> AuthResponse:
        password_hash = hash_password(payload.password)
        try:
            user = db.create_user(
                username=payload.username,
                email=payload.email,
                password_hash=password_hash,
            )
        except sqlite3.IntegrityError as exc:
            message = str(exc).lower()
            if "email" in message:
                detail = "该邮箱已被注册"
            elif "username" in message:
                detail = "该用户名已被占用"
            else:
                detail = "用户名或邮箱已存在"
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=detail) from exc

        token = create_access_token(
            user_id=user["id"],
            username=user["username"],
            secret=app.state.jwt_secret,
        )
        return AuthResponse(access_token=token, user=UserResponse(**user))

    @app.post("/api/auth/login", response_model=AuthResponse)
    def login(payload: LoginRequest) -> AuthResponse:
        user = db.get_user_by_identifier(payload.identifier)
        if user is None or not verify_password(payload.password, user["password_hash"]):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="用户名/邮箱或密码错误",
            )
        token = create_access_token(
            user_id=user["id"],
            username=user["username"],
            secret=app.state.jwt_secret,
        )
        public_user = {
            "id": user["id"],
            "username": user["username"],
            "email": user["email"],
            "created_at": user["created_at"],
        }
        return AuthResponse(access_token=token, user=UserResponse(**public_user))

    @app.get("/api/auth/me", response_model=UserResponse)
    def me(current_user: dict[str, Any] = Depends(get_current_user)) -> UserResponse:
        return UserResponse(**current_user)

    @app.post("/api/identifications", status_code=status.HTTP_202_ACCEPTED)
    def create_online_identification(
        payload: OnlineIdentificationRequest,
        current_user: dict[str, Any] = Depends(get_current_user),
    ) -> dict[str, Any]:
        library = inspect_reference_library(app.state.fingerprint_dir)
        if not library["available"]:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="服务端未找到可用的参考指纹库，请先确认 fingerprints/ 目录",
            )

        job_id = uuid.uuid4().hex
        job = db.create_job(
            job_id=job_id,
            user_id=current_user["id"],
            mode="online",
            status="queued",
            progress_total=len(payload.prompt_ids) + 1,
            current_stage="任务已创建，等待启动采样...",
            base_url=payload.base_url,
            provider=payload.provider,
            model_name=payload.model,
            request_param_preset=payload.request_param_preset,
            sample_count=payload.sample_count,
            distance_type=payload.distance_type,
            softmax_temperature=payload.softmax_temperature,
            prompt_ids=payload.prompt_ids,
        )

        submit_online_identification_job(
            db=db,
            job_id=job_id,
            base_url=payload.base_url,
            api_key=payload.api_key,
            model=payload.model,
            provider=payload.provider,
            endpoint=payload.endpoint,
            request_param_preset=payload.request_param_preset,
            sample_count=payload.sample_count,
            distance_type=payload.distance_type,
            softmax_temperature=payload.softmax_temperature,
            prompt_ids=payload.prompt_ids,
            fingerprint_dir=app.state.fingerprint_dir,
        )
        return job

    @app.post("/api/identifications/offline", status_code=status.HTTP_201_CREATED)
    def create_offline_identification(
        payload: OfflineIdentificationRequest,
        current_user: dict[str, Any] = Depends(get_current_user),
    ) -> dict[str, Any]:
        library = inspect_reference_library(app.state.fingerprint_dir)
        if not library["available"]:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="服务端未找到可用的参考指纹库，请先确认 fingerprints/ 目录",
            )
        job_id = uuid.uuid4().hex
        try:
            return run_offline_identification(
                db=db,
                job_id=job_id,
                user_id=current_user["id"],
                label=payload.label,
                observed_items=[item.model_dump() for item in payload.observed_distributions],
                distance_type=payload.distance_type,
                softmax_temperature=payload.softmax_temperature,
                fingerprint_dir=app.state.fingerprint_dir,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

    @app.get("/api/identifications")
    def list_identifications(
        limit: int = 30,
        current_user: dict[str, Any] = Depends(get_current_user),
    ) -> dict[str, Any]:
        bounded_limit = max(1, min(limit, 100))
        return {"items": db.list_user_jobs(user_id=current_user["id"], limit=bounded_limit)}

    @app.get("/api/identifications/{job_id}")
    def get_identification(
        job_id: str,
        current_user: dict[str, Any] = Depends(get_current_user),
    ) -> dict[str, Any]:
        job = db.get_job(job_id=job_id, user_id=current_user["id"])
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="未找到该检测任务",
            )
        return job

    @app.delete("/api/identifications/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_identification(
        job_id: str,
        current_user: dict[str, Any] = Depends(get_current_user),
    ) -> None:
        deleted = db.delete_user_job(job_id=job_id, user_id=current_user["id"])
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="未找到该检测任务",
            )

    if serve_frontend and FRONTEND_DIST_DIR.is_dir():
        assets_dir = FRONTEND_DIST_DIR / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not Found")
            candidate = FRONTEND_DIST_DIR / full_path
            if full_path and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(FRONTEND_DIST_DIR / "index.html")

    return app


app = create_app()
