"""HiveMemory FastAPI 应用入口"""

import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from hivememory import __version__
from hivememory.config.app import load_app_config
from hivememory.mcp_server import create_http_app, create_mcp_server
from hivememory.server.deps import (
    get_system,
    init_system,
    init_websocket_log_broadcasting,
    shutdown_system,
    shutdown_websocket_log_broadcasting,
)
from hivememory.server.error_handlers import APIError, install_error_handlers
from hivememory.server.logging_setup import configure_logging
from hivememory.server.management_credential import (
    MANAGEMENT_CREDENTIAL_COOKIE,
    MANAGEMENT_CREDENTIAL_PATH,
    ManagementCredentialMiddleware,
    is_desktop_mode,
    load_management_credential,
)
from hivememory.server.models.common import HealthResponse, ReadinessResponse
from hivememory.server.routers.access import router as access_router
from hivememory.server.routers.agents import router as agents_router
from hivememory.server.routers.chat import router as chat_router
from hivememory.server.routers.config import router as config_router
from hivememory.server.routers.import_bus import router as import_bus_router
from hivememory.server.routers.logs import router as logs_router
from hivememory.server.routers.memories import router as memories_router
from hivememory.server.routers.memory_tasks import router as memory_tasks_router
from hivememory.server.routers.models import router as models_router
from hivememory.server.routers.plugins import router as plugins_router
from hivememory.server.routers.providers import router as providers_router
from hivememory.server.routers.runtime_events import router as runtime_events_router
from hivememory.server.routers.sessions import router as sessions_router
from hivememory.server.routers.topics import router as topics_router
from hivememory.server.routers.workspace_assets import router as workspace_assets_router

if TYPE_CHECKING:
    from hivememory.system import HiveMemorySystem

logger = logging.getLogger(__name__)

# MCP 入口：外部 harness 经插件声明的 MCP server 检索、读取、写入与更新记忆。
# 门面在每次工具调用时取得，因此可以在模块导入时先于系统装配构造。


async def _seed_presets(system: "HiveMemorySystem") -> None:
    """完成初次部署的预设 Agent 写入；失败只记录日志、不留标记，下次启动重试，不影响服务。"""
    try:
        created = await system.seed_preset_agent_profiles()
    except Exception:
        logger.exception("初次部署写入预设 Agent 失败: reason=preset_agent_profiles_failed")
        return
    if created:
        logger.info("初次部署写入预设 Agent: agent_ids=%s", ",".join(created))


async def _warm_up_models(system: "HiveMemorySystem") -> None:
    """预热推理模型；失败只记录日志，不影响服务。"""
    try:
        await system.readiness_service.warmup_models()
    except Exception:
        logger.exception("推理模型预热失败: reason=model_warmup_failed")


async def _update_copied_plugins(system: "HiveMemorySystem") -> None:
    """升级之后重新安装 Claude Code 与 Codex 中复制安装的插件；失败只记录日志。"""
    try:
        await system.plugin_service.update_copied_plugins()
    except Exception:
        logger.exception("升级后更新插件失败: reason=plugin_update_failed")


async def _release_system(background: list[asyncio.Task[None]]) -> None:
    """结束后台任务，停止系统，再关闭日志广播；一步出错或被取消，后面的照常执行。

    后台任务先全部退出，系统停止时不再有任务使用它。
    """
    try:
        for task in background:
            task.cancel()
        # 任务的失败由任务自己写入日志。等待中被取消时，gather 同样等任务都退出才传出取消。
        await asyncio.gather(*background, return_exceptions=True)
    finally:
        try:
            await shutdown_system()
        finally:
            await shutdown_websocket_log_broadcasting()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理 — 初始化/销毁 HiveMemorySystem 单例"""
    loop = asyncio.get_running_loop()

    def _loop_exception_handler(_loop, context):
        exc = context.get("exception")
        if exc is not None:
            logger.error("事件循环未处理异常: %s", exc, exc_info=exc)
            return
        logger.error("事件循环未处理异常: %s", context.get("message", "unknown"))

    loop.set_exception_handler(_loop_exception_handler)
    # 两种启动方式（模块入口与直接运行 uvicorn）都经这里：先按配置设置日志，
    # 装配期间的日志才按配置输出。
    config = load_app_config()
    configure_logging(config.logging)
    # 读入之前，中间件把 /api/ 下除导入之外的请求一律按凭据无效拒绝。桌面模式的凭据
    # 已由入口从桌面主进程收到，不读写凭据文件。
    if not is_desktop_mode(app):
        app.state.management_credential = load_management_credential(MANAGEMENT_CREDENTIAL_PATH)
    # MCP 会话管理器在装配系统之前进入、在系统停止之后退出：挂进宿主后 SDK
    # 自己的 lifespan 不会执行。系统停止时先关闭认证网关，此后的工具调用得到
    # “服务不可用”的工具结果。
    # MCP 服务的说明与工具描述随语言设置，读取配置之后才能构造；/mcp 路由在导入时已经
    # 登记，请求转交给这里构造的应用。
    mcp_server = create_mcp_server(get_system, config.i18n.language)
    _mcp_endpoint.app = create_http_app(mcp_server)
    async with mcp_server.session_manager.run():
        logger.info("正在初始化 HiveMemorySystem...")
        # 取得系统之后，无论在哪一步失败、取消还是正常退出，都由这里收尾。
        system = init_system(config)
        background: list[asyncio.Task[None]] = []
        try:
            await system.start()
            # 插件 skill 按语言设置写入插件目录，先于下面复制安装插件的自动更新。
            system.plugin_service.write_skill(config.i18n.language)

            init_websocket_log_broadcasting(system.config)

            # 预设 Agent 是 Profile 文件，写入不需要模型，在接受请求之前完成；
            # 推理模型在后台预热，不阻塞服务启动。
            await _seed_presets(system)
            background.append(asyncio.create_task(_warm_up_models(system)))
            # 安装版覆盖安装之后，插件目录随程序换成新版本；复制安装的插件要重新安装才能
            # 读到。开发方式的 checkout 由开发者自己更新，不在启动时改动 harness。
            if is_desktop_mode(app):
                background.append(asyncio.create_task(_update_copied_plugins(system)))

            logger.info("HiveMemorySystem 就绪，服务启动完成")
            yield
        except BaseException:
            try:
                await _release_system(background)
            except (Exception, asyncio.CancelledError):
                # 向外传出的是原来的失败或取消，收尾的错误只留在日志里。
                logger.exception("服务中断后的收尾出错: reason=release_failed")
            raise
        await _release_system(background)
        logger.info("HiveMemorySystem 已关闭")


app = FastAPI(
    title="HiveMemory API",
    description="HiveMemory 记忆系统 HTTP API",
    version=__version__,
    lifespan=lifespan,
)

# 管理凭据的校验必须位于 CORS 之内：跨域预检由 CORS 直接回应，不要求凭据。
# 后登记的中间件在外层，因此它先于 CORS 登记。
app.add_middleware(ManagementCredentialMiddleware)

# CORS 中间件 — 允许前端开发服务器跨域
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:6918",  # 自定义前端端口
        "http://127.0.0.1:6918",  # 自定义前端端口
        "http://localhost:3000",  # 旧版端口
        "http://127.0.0.1:3000",  # 旧版端口
        "http://localhost:5173",  # Vite 默认端口（可能被 Windows 保留）
        "http://127.0.0.1:5173",  # Vite 默认端口（可能被 Windows 保留）
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# 请求日志中间件
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    elapsed_ms = (time.time() - start) * 1000
    logger.debug(
        "%s %s → %s (%.0fms)", request.method, request.url.path, response.status_code, elapsed_ms
    )
    return response


install_error_handlers(app)


# 健康检查 (Liveness)
@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(status="ok", version=__version__)


# 就绪检查 (Readiness) — 推理模型是否就绪；空闲卸载后仍为就绪，不代表模型此刻在内存中
@app.get("/health/ready")
async def readiness():
    system = get_system()
    readiness_state = await system.readiness_service.readiness()
    if readiness_state["models_ready"]:
        return ReadinessResponse(status="ready", models_ready=True)
    return JSONResponse(
        status_code=503,
        content=readiness_state,
    )


# 注册路由
app.include_router(access_router, prefix="/api/v1")
app.include_router(plugins_router, prefix="/api/v1")
app.include_router(agents_router, prefix="/api/v1")
app.include_router(chat_router, prefix="/api/v1")
app.include_router(sessions_router, prefix="/api/v1")
app.include_router(config_router, prefix="/api/v1")
app.include_router(import_bus_router, prefix="/api/v1")
app.include_router(logs_router, prefix="/api/v1")
app.include_router(memories_router, prefix="/api/v1")
app.include_router(memory_tasks_router, prefix="/api/v1")
app.include_router(models_router, prefix="/api/v1")
app.include_router(providers_router, prefix="/api/v1")
app.include_router(runtime_events_router, prefix="/api/v1")
app.include_router(topics_router, prefix="/api/v1")
app.include_router(workspace_assets_router, prefix="/api/v1")


class _MCPEndpoint:
    """/mcp 的 ASGI 端点：路由在导入时登记，MCP 应用在 lifespan 中按语言设置构造后交给它。

    实例不是函数，Starlette 的路由把它当作 ASGI 应用，不限定方法，原样交给它处理。
    """

    def __init__(self) -> None:
        self.app: ASGIApp | None = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self.app is None:
            raise RuntimeError("MCP 应用尚未构造：lifespan 还没有开始")
        await self.app(scope, receive, send)


_mcp_endpoint = _MCPEndpoint()

# MCP 端点必须在 SPA 兜底路由之前登记。以路由而不是挂载接入：挂载在 /mcp
# 的子应用只匹配 /mcp/ 下的路径，插件声明的 /mcp 会被重定向。
app.router.routes.append(Route("/mcp", endpoint=_mcp_endpoint))

# ==========================================
# 前后端整合与静态资源挂载 (生产环境与开发环境切换)
# ==========================================

# 默认情况下，前端由 Vite 独立启动（开发模式）。
# 若设置 HIVEMEMORY_SERVE_FRONTEND=true，则由 FastAPI 直接提供构建好的前端页面（生产/测试模式）。
SERVE_FRONTEND = os.getenv("HIVEMEMORY_SERVE_FRONTEND", "false").lower() == "true"

# 定位前端构建产物目录
# app.py 所在目录向上 4 级到达项目根目录，再进入 frontend/dist
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
DEFAULT_FRONTEND_DIST_DIR = os.path.join(PROJECT_ROOT, "frontend", "dist")
FRONTEND_DIST_DIR = os.path.abspath(
    os.path.expanduser(os.getenv("HIVEMEMORY_FRONTEND_DIST_DIR", DEFAULT_FRONTEND_DIST_DIR))
)


def mount_frontend(app: FastAPI, dist_dir: str) -> None:
    """由后端提供构建好的前端：挂载静态资源，未匹配的非 API 路径返回页面。

    返回页面时下发管理凭据 cookie，页面的同源请求、SSE 与 WebSocket 都会自动携带它。
    HttpOnly 使页面脚本读不到凭据，SameSite=Strict 使其他站点发起的请求不携带它。
    桌面模式下不下发：凭据由桌面主进程放进窗口的会话，其他程序请求页面拿不到它。
    """
    # 挂载前端静态资源文件夹（Vite 构建通常在 assets 下）
    assets_dir = os.path.join(dist_dir, "assets")
    if os.path.exists(assets_dir):
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    # SPA (单页应用) 兜底路由
    # 将所有未匹配的非 API 请求转发给 index.html，由前端 React Router 接管
    @app.get("/{catchall:path}")
    async def serve_spa(catchall: str, request: Request):
        if catchall == "api" or catchall.startswith("api/"):
            raise APIError("request.not_found")

        dist_root = os.path.realpath(dist_dir)
        requested_path = os.path.realpath(os.path.join(dist_root, catchall))
        try:
            if os.path.commonpath([dist_root, requested_path]) != dist_root:
                return JSONResponse(status_code=404, content={"error": "Not Found"})
        except ValueError:
            return JSONResponse(status_code=404, content={"error": "Not Found"})

        if os.path.isfile(requested_path):
            return FileResponse(requested_path)

        index_path = os.path.join(dist_root, "index.html")
        if os.path.exists(index_path):
            response = FileResponse(index_path)
            if not is_desktop_mode(request.app):
                response.set_cookie(
                    MANAGEMENT_CREDENTIAL_COOKIE,
                    request.app.state.management_credential,
                    httponly=True,
                    samesite="strict",
                    path="/",
                )
            return response
        else:
            return JSONResponse(status_code=404, content={"error": "Frontend index.html not found"})


if SERVE_FRONTEND:
    if os.path.isdir(FRONTEND_DIST_DIR):
        logger.info("启用前端静态资源代理: %s", FRONTEND_DIST_DIR)
        mount_frontend(app, FRONTEND_DIST_DIR)
    else:
        logger.warning(
            "未找到前端构建目录 %s。请先在 frontend 目录下执行 'npm run build'。", FRONTEND_DIST_DIR
        )
