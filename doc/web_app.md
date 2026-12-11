# Vestigia Web 前后端使用说明

Vestigia Web 提供完整的浏览器界面与后端 API，支持用户注册/登录、提交自己的 `Base URL` + `API Key / Token` + `Model`，实时采样行为探针并计算最可能归属的底层模型概率排名。

## 架构概览

- **后端**（`backend/`）：FastAPI + SQLite + Vestigia 核心引擎
  - 账户认证：`scrypt` 加盐密码哈希 + HS256 JWT Bearer Token
  - 安全保障：用户提交的 `API Key / Token` **仅在当次后台采样期间驻留内存，绝不写入数据库或日志**，错误回显时亦会自动脱敏
  - 异步检测：提交任务后后台逐探针采样并实时更新进度；完成后同时输出 **TVD** 与 **JSD** 双指标排序
- **前端**（`frontend/`）：React 19 + TypeScript + Vite + Tailwind CSS v4
  - 注册/登录页、在线 API 检测表单、**自定义探针管理与试解析**、离线分布快速体验、实时进度看板、Top-1 结论高亮、候选模型概率排行、逐探针分布拆解与历史记录侧边栏

## 依赖安装

```bash
# 后端依赖
python -m pip install -e ".[web]"

# 前端依赖
cd frontend && npm install
```

## 启动方式

### 方式一：单端口直接运行（推荐快速体验）

先构建前端静态文件，再由 FastAPI 统一托管前端与 `/api/*`：

```bash
cd frontend && npm run build && cd ..
uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

打开浏览器访问：`http://localhost:8000`

### 方式二：前后端分离开发模式（热更新）

终端 1（后端）：

```bash
uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
```

终端 2（前端，内置 `/api` 代理至 `127.0.0.1:8000`）：

```bash
cd frontend && npm run dev
```

打开浏览器访问：`http://localhost:5173`

## 可选环境变量

可在 `.env` 或 Shell 中配置：

| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `VESTIGIA_FINGERPRINT_DIR` | `./fingerprints` | 参考指纹库目录 |
| `VESTIGIA_WEB_DB_PATH` | `./backend/data/vestigia_web.db` | SQLite 数据库路径 |
| `VESTIGIA_JWT_SECRET` | 自动生成并保存在 `backend/data/.jwt_secret` | JWT 签名密钥 |
| `VESTIGIA_JWT_EXPIRE_SECONDS` | `604800`（7 天） | 登录 Token 有效期（秒） |
| `VESTIGIA_CORS_ORIGINS` | 本地 `5173` / `8000` | 允许跨域来源，逗号分隔 |
