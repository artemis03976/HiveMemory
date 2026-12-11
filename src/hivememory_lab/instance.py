"""建立、运行与删除试验实例：与日常实例、开发实例都隔离的 HiveMemory 实例，供评测与对照使用。

一个试验实例是一次运行目录下的数据根 ``instance``，有自己的配置覆盖、访问登记、Qdrant 存储、
日志与端口，每次运行从空库开始。模型清单与提供商凭据取自开发 checkout 的个人配置
（``configs/models.yaml``、``configs/providers.secrets.yaml``）与 ``.env`` 中的
``HIVEMEMORY__PROVIDERS__*``，只复制或传给试验实例，不写进仓库；嵌入与重排模型直接用开发
checkout 的 ``data/model_cache``，不重复下载。Qdrant 取 ``.hivememory/dev.env`` 的
``QDRANT_BIN``，与开发时同一个版本。

试验实例只经 HTTP 使用，与日常的桌面安装版、开发实例的区别只在数据根与端口：

- 每个登记的用户有自己的默认 Workspace（请求头 ``X-User-ID``），记忆互不可见；
- 对话由一个导入来源经 ``POST /api/v1/import/turns`` 写入，凭据保存在数据根的
  ``configs/principals.secrets.yaml``，只允许声明登记的 Agent（一个或多个）与用户；
- 管理请求用后端首次启动时写到数据根的 ``configs/management.token``；
- 生成模型、结算方式与语言写在 ``configs/config.local.yaml``，Gateway 与其余配置沿用主配置。

用于历史导入的实例（``create --history-import``）让原始会话记录只进入话题：配置覆盖另外关闭
记忆提取，把停下才触发的写进展记录与沉淀的时限调到导入期间不会到达，话题扫描每秒一次；导入
来源允许 Claude Code 与 Codex 两个缺省 Agent。开着生成的历史导入（规格的 ``history_generation``）
不关闭记忆提取，其余相同：沉淀照常按积量与池满腾位置发生，导入方在窗口末尾沉淀话题池中剩下的话题。

驱动试验实例的各评测集适配共用这里的 HTTP 请求：``InstanceClient`` 按轮导入对话、以管理凭据读取与
检索一个用户的 Workspace；``settle_and_drain`` 沉淀话题池中的全部话题并等生成任务结束；
``list_memories`` 读出一个 Workspace 的全部记忆。

子命令：

- ``create``：建立运行目录与数据根，写入配置覆盖与访问登记；运行目录已存在时拒绝；
- ``serve``：在前台运行 Qdrant 与后端，直到 Ctrl+C 或 ``stop``，退出时先请后端正常关闭；
- ``stop``：请正在 ``serve`` 的实例退出；
- ``status``：打印实例的规格，以及端口上是否有服务；
- ``delete``：删除整个运行目录；实例还在运行时拒绝。

评测（例如 ``hivememory_lab.eval.halumem``）直接调用 ``create`` 与 ``run_instance``，一次运行内
自己启动与停止实例。手动操作时运行 ``python scripts/eval/trial_instance.py <子命令> <运行目录>``。
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import contextlib
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import yaml
from dotenv import dotenv_values

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_CACHE = REPO_ROOT / "data" / "model_cache"
DEV_ENV = REPO_ROOT / ".hivememory" / "dev.env"

# Qdrant 不支持长路径：记忆文件位于数据根之下约 140 个字符处，数据根本身不能更长。
MAX_DATA_ROOT_CHARS = 100

# 日常实例（桌面安装版）的端口；试验实例占用它们时，harness 的真实流量会写进实验数据。
RESERVED_PORTS = frozenset({8769, 6333, 6334})

DEFAULT_PORTS = (18769, 16333, 16334)
IMPORT_PRINCIPAL_ID = "trial:importer"
MAIN_WORKSPACE_ID = "main_workspace"
DEFAULT_AGENT_ID = "trial-assistant"

# 历史导入时导入来源声明的 Agent：Claude Code 与 Codex 连接器的缺省 Agent。
HISTORY_IMPORT_AGENT_IDS = ("claude_code", "codex")
# 停下才触发的写进展记录与沉淀的时限（秒，十年）：导入期间不会到达，进展记录只按积量写，
# 结果不随导入的快慢变化。
HISTORY_IMPORT_IDLE_SECONDS = 10 * 365 * 24 * 3600
# 话题扫描的间隔（秒）：导入器每轮要等过一次扫描，生产的 30 秒会让每轮都等这么久。
HISTORY_IMPORT_SCAN_SECONDS = 1.0

# 后端与 Qdrant 从调用方继承的环境变量：运行进程与找到用户目录所需的系统变量，以及访问模型
# 提供商时的代理与证书设置。名字不分大小写比较，``http_proxy`` 这类小写形式也继承。其余一概
# 不继承，两个进程的配置只来自数据根与启动时显式传入的几项：调用方的环境里可能有别的实例的配置
# 与无关的凭据。
INHERITED_ENV = frozenset(
    {
        "PATH",
        "SYSTEMROOT",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
        "HOME",
        "TMPDIR",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "ALL_PROXY",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
    }
)

# 沉淀之后等生成任务结束的上限与轮询间隔；馆长一次沉淀最长约几分钟，合并任务排在它之后。
SETTLE_TIMEOUT_SECONDS = 1800
SETTLE_POLL_SECONDS = 2
UNFINISHED_TASK_STATUSES = frozenset({"pending", "running"})
MEMORY_PAGE_SIZE = 100
# 导入一轮遇到连接失败或 5xx 时最多尝试的次数，两次之间依次等 2、4、8 秒。
IMPORT_ATTEMPTS = 4

# 带模型用量的运行时事件，按用量的去处：生成任务的终态与话题维护的结局带 ``model_usage``（按模型
# 标识分开），话题路由完成的事件带 ``topic_routing_usage``（不带模型标识）。
USAGE_PARTS = {
    "memory.task.completed": "generation",
    "memory.task.failed": "generation",
    "memory.task.cancelled": "generation",
    "topic.progress_recorded": "maintenance",
    "topic.named": "maintenance",
}
ROUTING_EVENT = "gateway.workflow.completed"
ROUTING_MODEL = "gateway"

QDRANT_READY_SECONDS = 60
# 后端就绪要等推理模型加载，首次启动可能要几分钟。
BACKEND_READY_SECONDS = 600
BACKEND_STOP_SECONDS = 180

SPEC_FILE = "instance.json"
STOP_FILE = "stop"


@dataclass(frozen=True)
class TrialSpec:
    """一个试验实例的规格；建立时写进 ``instance.json``，之后不再改变。

    ``agent_ids`` 是导入来源允许声明的 Agent；``history_import`` 表示实例用于历史导入，配置覆盖
    另外写历史导入的几项；``history_generation`` 表示历史导入时不关闭记忆提取。它排在最后并有
    缺省值：没有这一项的旧规格是不开生成的实例，照常读出。
    """

    users: tuple[str, ...]
    agent_ids: tuple[str, ...]
    history_import: bool
    settle_mode: str
    generation_model: str
    language: str
    backend_port: int
    qdrant_http_port: int
    qdrant_grpc_port: int
    log_level: str
    history_generation: bool = False


@dataclass(frozen=True)
class InstanceEndpoints:
    """运行中的试验实例：地址与两种凭据。"""

    base_url: str
    management_token: str
    import_token: str
    principal_id: str


class TrialInstanceError(RuntimeError):
    """试验实例无法建立、启动或停止，或驱动它的一个请求失败；信息直接给出原因。"""


def data_root(run_dir: Path) -> Path:
    return run_dir.resolve() / "instance"


def load_spec(run_dir: Path) -> TrialSpec:
    """读出规格；只登记了一个 ``agent_id`` 的旧规格拒绝，这样的实例要重新建立。"""
    raw = json.loads((run_dir / SPEC_FILE).read_text(encoding="utf-8"))["spec"]
    if "agent_id" in raw:
        raise TrialInstanceError(
            f"{run_dir / SPEC_FILE} 是旧规格（只有一个 agent_id），重新建立这个试验实例"
        )
    return TrialSpec(**{**raw, "users": tuple(raw["users"]), "agent_ids": tuple(raw["agent_ids"])})


def repo_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() or "unknown"


# ---------------------------------------------------------------- create


def create(run_dir: Path, spec: TrialSpec) -> None:
    """建立运行目录与数据根；运行目录已存在时拒绝，保证每个实例从空库开始。"""
    if run_dir.exists():
        raise TrialInstanceError(f"运行目录已存在：{run_dir}")
    root = data_root(run_dir)
    if len(str(root)) > MAX_DATA_ROOT_CHARS:
        raise TrialInstanceError(
            f"数据根超过 {MAX_DATA_ROOT_CHARS} 个字符（Qdrant 的路径限制）：{root}"
        )
    for port in (spec.backend_port, spec.qdrant_http_port, spec.qdrant_grpc_port):
        if port in RESERVED_PORTS:
            raise TrialInstanceError(f"端口 {port} 属于日常实例，试验实例不能使用")
    if not MODEL_CACHE.is_dir():
        raise TrialInstanceError(f"没有找到模型缓存：{MODEL_CACHE}")
    qdrant_bin()

    configs = root / "configs"
    configs.mkdir(parents=True)
    (root / "logs").mkdir()
    _write_yaml(configs / "config.local.yaml", _config_overlay(root, spec))
    _write_yaml(configs / "system_principals.yaml", _principals(spec))
    _write_yaml(configs / "workspace_actors.yaml", _workspace_actors(spec))
    _write_yaml(
        configs / "principals.secrets.yaml",
        {"credentials": {IMPORT_PRINCIPAL_ID: secrets.token_urlsafe(32)}},
    )
    for name in ("models.yaml", "providers.secrets.yaml"):
        source = REPO_ROOT / "configs" / name
        if source.is_file():
            shutil.copyfile(source, configs / name)
    record = {
        "created_at": datetime.now(UTC).isoformat(),
        "repo_commit": repo_commit(),
        "spec": asdict(spec),
    }
    (run_dir / SPEC_FILE).write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _write_yaml(path: Path, document: object) -> None:
    path.write_text(yaml.safe_dump(document, allow_unicode=True, sort_keys=False), encoding="utf-8")


def _config_overlay(root: Path, spec: TrialSpec) -> dict[str, object]:
    """覆盖主配置中与试验有关的项；只改生成一侧，Gateway 与其余配置沿用主配置。

    用于历史导入时另外调远停下才触发的两个时限、缩短话题扫描的间隔，不开生成时关闭记忆提取。
    """
    logs = root / "logs"
    generation: dict[str, object] = {"settle_mode": spec.settle_mode}
    patchouli: dict[str, object] = {
        "llm": {"model_id": spec.generation_model},
        "storage": {"port": spec.qdrant_http_port, "grpc_port": spec.qdrant_grpc_port},
        "generation": generation,
        "retrieval": {"reranker": {"cache_dir": str(MODEL_CACHE)}},
    }
    overlay: dict[str, object] = {
        "i18n": {"language": spec.language},
        "logging": {
            "level": spec.log_level,
            "file_path": str(logs / "backend.log"),
            "event_file_path": str(logs / "runtime-events.jsonl"),
            "console_output": False,
        },
        "shared": {"embedding": {"default": {"cache_dir": str(MODEL_CACHE)}}},
        "patchouli": patchouli,
    }
    if spec.history_import:
        if not spec.history_generation:
            generation["extractor"] = {"enabled": False}
        patchouli["perception"] = {
            "progress_record_after_seconds": HISTORY_IMPORT_IDLE_SECONDS,
            "settle_after_seconds": HISTORY_IMPORT_IDLE_SECONDS,
        }
        overlay["scheduler"] = {
            "tasks": {"perception_scan_interval_seconds": HISTORY_IMPORT_SCAN_SECONDS}
        }
    return overlay


def _principals(spec: TrialSpec) -> dict[str, object]:
    """HTTP server 与系统自身两条来源与模板相同，另加一个只能导入的来源。"""
    return {
        "principals": [
            {
                "principal_id": "hivememory:http-server",
                "kind": "http-server",
                "enabled": True,
                "adapters": ["http"],
                "allow_system_actor": True,
            },
            {
                "principal_id": "hivememory:system",
                "kind": "local-process",
                "enabled": True,
                "adapters": ["local"],
                "allow_system_actor": True,
            },
            {
                "principal_id": IMPORT_PRINCIPAL_ID,
                "kind": "import",
                "enabled": True,
                "adapters": ["import"],
                "allowed_user_ids": list(spec.users),
                "allowed_agent_ids": list(spec.agent_ids),
            },
        ]
    }


def _workspace_actors(spec: TrialSpec) -> dict[str, object]:
    """每个用户一条用户级记录（导入只需要准入，不登记 actor 操作）与一条 system 记录。"""
    records: list[dict[str, object]] = []
    for user in spec.users:
        identity = {"owner_user_id": user, "workspace_id": MAIN_WORKSPACE_ID, "user_id": user}
        records.append({**identity, "allowed_operations": []})
        records.append({**identity, "agent_id": "system"})
    return {"workspace_actors": records}


# ---------------------------------------------------------------- run


def qdrant_bin() -> Path:
    path = dotenv_values(DEV_ENV).get("QDRANT_BIN") if DEV_ENV.is_file() else None
    if not path or not Path(path).is_file():
        raise TrialInstanceError(f"{DEV_ENV} 中没有可用的 QDRANT_BIN")
    return Path(path)


def ensure_ports_free(spec: TrialSpec) -> None:
    """端口被占用时直接失败：不连接、不复用别的进程。"""
    for port in (spec.backend_port, spec.qdrant_http_port, spec.qdrant_grpc_port):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                raise TrialInstanceError(f"端口 {port} 已被占用")


def _provider_env() -> dict[str, str]:
    """开发 checkout 的 ``.env`` 中的提供商凭据；试验实例以数据根为工作目录，读不到它。"""
    values = dotenv_values(REPO_ROOT / ".env") if (REPO_ROOT / ".env").is_file() else {}
    return {
        key: value
        for key, value in values.items()
        if key.startswith("HIVEMEMORY__PROVIDERS__") and value is not None
    }


def _inherited_env() -> dict[str, str]:
    """调用方环境中名字在 ``INHERITED_ENV`` 里的变量。"""
    return {name: value for name, value in os.environ.items() if name.upper() in INHERITED_ENV}


def _spawn(command: list[str], *, cwd: Path, env: dict[str, str], log: Path) -> subprocess.Popen:
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP
    with log.open("ab") as output:
        return subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            creationflags=flags,
            start_new_session=sys.platform != "win32",
        )


def _wait_ready(url: str, process: subprocess.Popen, label: str, seconds: int) -> None:
    deadline = time.monotonic() + seconds
    with httpx.Client(trust_env=False, timeout=5) as client:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise TrialInstanceError(f"{label} 启动后退出，退出码 {process.returncode}")
            with contextlib.suppress(httpx.HTTPError):
                if client.get(url).status_code == 200:
                    return
            time.sleep(1)
    raise TrialInstanceError(f"{label} 在 {seconds} 秒内没有就绪：{url}")


def _stop_backend(process: subprocess.Popen) -> None:
    """请后端正常退出：它会结算话题并保存未完成的生成工作；超时才强制结束。"""
    if process.poll() is not None:
        return
    if sys.platform == "win32":
        process.send_signal(signal.CTRL_BREAK_EVENT)
    else:
        process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=BACKEND_STOP_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _stop_qdrant(process: subprocess.Popen) -> None:
    """Qdrant 在确认写入前先写 WAL，直接结束也能在下次启动时恢复。"""
    if process.poll() is None:
        process.terminate()
        process.wait()


@contextlib.contextmanager
def run_instance(run_dir: Path) -> Iterator[InstanceEndpoints]:
    """启动试验实例，交出地址与凭据；退出时先停后端、再停 Qdrant。"""
    spec = load_spec(run_dir)
    root = data_root(run_dir)
    ensure_ports_free(spec)
    logs = root / "logs"
    qdrant_env = {
        **_inherited_env(),
        "QDRANT__STORAGE__STORAGE_PATH": str(root / "qdrant"),
        "QDRANT__SERVICE__HOST": "127.0.0.1",
        "QDRANT__SERVICE__HTTP_PORT": str(spec.qdrant_http_port),
        "QDRANT__SERVICE__GRPC_PORT": str(spec.qdrant_grpc_port),
    }
    qdrant = _spawn([str(qdrant_bin())], cwd=root, env=qdrant_env, log=logs / "qdrant.log")
    backend: subprocess.Popen | None = None
    try:
        _wait_ready(
            f"http://127.0.0.1:{spec.qdrant_http_port}/readyz",
            qdrant,
            "Qdrant",
            QDRANT_READY_SECONDS,
        )
        backend_env = {
            **_inherited_env(),
            **_provider_env(),
            "HIVEMEMORY_DATA_ROOT": str(root),
            "HIVEMEMORY_SERVE_FRONTEND": "false",
        }
        command = [
            sys.executable,
            "-m",
            "uvicorn",
            "hivememory.server.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(spec.backend_port),
        ]
        backend = _spawn(command, cwd=root, env=backend_env, log=logs / "backend.stdout.log")
        base_url = f"http://127.0.0.1:{spec.backend_port}"
        _wait_ready(f"{base_url}/health/ready", backend, "后端", BACKEND_READY_SECONDS)
        configs = root / "configs"
        credentials = yaml.safe_load((configs / "principals.secrets.yaml").read_text("utf-8"))
        yield InstanceEndpoints(
            base_url=base_url,
            management_token=(configs / "management.token").read_text(encoding="utf-8").strip(),
            import_token=credentials["credentials"][IMPORT_PRINCIPAL_ID],
            principal_id=IMPORT_PRINCIPAL_ID,
        )
    finally:
        if backend is not None:
            _stop_backend(backend)
        _stop_qdrant(qdrant)


def serve(run_dir: Path) -> None:
    """前台运行，直到 Ctrl+C 或 ``stop`` 写下停止文件。"""
    stop_file = run_dir / STOP_FILE
    stop_file.unlink(missing_ok=True)
    with run_instance(run_dir) as endpoints:
        print(f"ready base_url={endpoints.base_url}", flush=True)
        try:
            while not stop_file.exists():
                time.sleep(1)
        except KeyboardInterrupt:
            pass
    stop_file.unlink(missing_ok=True)
    print("stopped", flush=True)


def management_headers(endpoints: InstanceEndpoints, user: str) -> dict[str, str]:
    """以管理凭据访问一个用户的默认 Workspace。"""
    return {"Authorization": f"Bearer {endpoints.management_token}", "X-User-ID": user}


async def _get_json(
    http: httpx.AsyncClient, path: str, headers: dict[str, str], **params: Any
) -> Any:
    response = await http.get(path, params=params, headers=headers)
    if response.status_code != 200:
        raise TrialInstanceError(f"GET {path} {response.status_code}: {response.text[:500]}")
    return response.json()


@dataclass(frozen=True)
class InstanceClient:
    """运行中的试验实例的 HTTP 接口：导入以导入来源认证、声明规格中唯一的 Agent，其余以管理凭据、
    按用户的 Workspace。"""

    http: httpx.AsyncClient
    endpoints: InstanceEndpoints
    agent_id: str

    async def import_turn(self, user: str, body: dict[str, Any]) -> dict[str, Any]:
        """导入一轮；连接失败与 5xx 退避重试，422 与 413 作为拒绝返回，其余 4xx 停下。"""
        headers = {
            "Authorization": f"Bearer {self.endpoints.import_token}",
            "X-Principal-ID": self.endpoints.principal_id,
            "X-User-ID": user,
        }
        for attempt in range(IMPORT_ATTEMPTS):
            try:
                response = await self.http.post("/api/v1/import/turns", json=body, headers=headers)
            except httpx.TransportError as error:
                if attempt == IMPORT_ATTEMPTS - 1:
                    raise TrialInstanceError(f"导入连接失败: {type(error).__name__}") from error
            else:
                if response.status_code == 200:
                    accepted: dict[str, Any] = response.json()
                    return accepted
                if response.status_code in (413, 422):
                    return {"status": "rejected", "detail": response.text[:500]}
                if response.status_code < 500:
                    raise TrialInstanceError(
                        f"导入被拒绝 {response.status_code}: {response.text[:500]}"
                    )
                if attempt == IMPORT_ATTEMPTS - 1:
                    raise TrialInstanceError(
                        f"导入失败 {response.status_code}: {response.text[:500]}"
                    )
            await asyncio.sleep(2 ** (attempt + 1))
        raise AssertionError("unreachable")

    async def get(self, user: str, path: str, **params: Any) -> Any:
        return await _get_json(self.http, path, management_headers(self.endpoints, user), **params)

    async def search(self, user: str, query: str, *, limit: int) -> list[dict[str, Any]]:
        """以管理路由检索一个用户的 Workspace，返回完整的记忆（含正文）。

        管理路由只按稠密向量的相似度排序，不设阈值，也不经重排；与 Agent 经 MCP 检索得到的结果不同。
        """
        page = await self.get(user, "/api/v1/memories", query=query, limit=limit)
        memories: list[dict[str, Any]] = page["memories"]
        return memories


async def settle_and_drain(http: httpx.AsyncClient, headers: dict[str, str]) -> dict[str, int]:
    """沉淀并退役 Workspace 话题池中的全部话题，等到生成任务（含之后的合并任务）都结束。

    返回各状态的任务数。话题在沉淀之前被池满腾位置带走时返回 404，它的任务照样在任务列表里。
    """
    topics = await _get_json(http, "/api/v1/topics", headers)
    for topic in topics["topics"]:
        response = await http.post(f"/api/v1/topics/{topic['topic_id']}/settle", headers=headers)
        if response.status_code not in (200, 404):
            raise TrialInstanceError(f"沉淀失败 {response.status_code}: {response.text[:500]}")
    deadline = time.monotonic() + SETTLE_TIMEOUT_SECONDS
    while True:
        tasks = (await _get_json(http, "/api/v1/memory-tasks", headers))["tasks"]
        unfinished = [task for task in tasks if task["status"] in UNFINISHED_TASK_STATUSES]
        if not unfinished:
            return dict(collections.Counter(task["status"] for task in tasks))
        if time.monotonic() > deadline:
            raise TrialInstanceError(
                f"{len(unfinished)} 个生成任务在 {SETTLE_TIMEOUT_SECONDS} 秒内没有结束"
            )
        await asyncio.sleep(SETTLE_POLL_SECONDS)


async def list_memories(
    http: httpx.AsyncClient, headers: dict[str, str]
) -> dict[str, dict[str, Any]]:
    """Workspace 中的全部记忆，按记忆标识。"""
    result: dict[str, dict[str, Any]] = {}
    cursor: str | None = None
    while True:
        params: dict[str, Any] = {"limit": MEMORY_PAGE_SIZE}
        if cursor:
            params["cursor"] = cursor
        page = await _get_json(http, "/api/v1/memories", headers, **params)
        for memory in page["memories"]:
            result[memory["id"]] = memory
        cursor = page.get("next_cursor")
        if not cursor:
            return result


# 话题的维护：写进展记录与命名。它们开始时发结局为 started 的事件，之后发写下或失败的结局。
MAINTENANCE_EVENTS = frozenset({"topic.progress_recorded", "topic.named"})
MAINTENANCE_POLL_SECONDS = 0.2


class EventTail:
    """增量读取试验实例的运行时事件文件，只读完整的行。

    文件在本地午夜切分：旧文件改名为带日期后缀的文件，新文件从头写起。读到文件比上次读到的位置
    短时，先读完切出去的那个文件，再从新文件的开头读。
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._offset = path.stat().st_size

    def read(self) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        if self._path.stat().st_size < self._offset:
            rotated = sorted(self._path.parent.glob(self._path.name + ".*"))[-1]
            events.extend(self._read_from(rotated))
            self._offset = 0
        events.extend(self._read_from(self._path))
        return events

    def _read_from(self, path: Path) -> list[dict[str, Any]]:
        events = []
        with path.open("rb") as stream:
            stream.seek(self._offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                self._offset += len(line)
                events.append(json.loads(line))
        return events


def wait_for_maintenance(
    events: EventTail, limit: float, quiet: float
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """等到没有未结束的话题维护、并且之后安静了 ``quiet`` 秒；返回等待的结果与读到的事件。

    维护以 (事件类型, 话题) 计：``started`` 加一，结局减一，没有开始事件的结局（之前超时的维护）
    不计。话题退役时它的维护不再等：退役之后维护什么也写不下，只有开始事件。
    """
    window: list[dict[str, Any]] = []
    pending: collections.Counter[tuple[str, str]] = collections.Counter()
    started = time.monotonic()
    quiet_since = started
    while True:
        for event in events.read():
            window.append(event)
            topic_id = event.get("topic_id")
            if event["event_type"] == "topic.settled" and (event.get("data") or {}).get("retired"):
                for key in [key for key in pending if key[1] == topic_id]:
                    del pending[key]
            if event["event_type"] not in MAINTENANCE_EVENTS or not topic_id:
                continue
            quiet_since = time.monotonic()
            key = (event["event_type"], topic_id)
            if event.get("status") == "started":
                pending[key] += 1
            elif pending[key] > 0:
                pending[key] -= 1
            if pending[key] <= 0:
                del pending[key]
        now = time.monotonic()
        if not pending and now - quiet_since >= quiet:
            return {"status": "settled", "seconds": round(now - started, 1)}, window
        if now - started >= limit:
            unfinished = sorted(f"{event_type} {topic_id}" for event_type, topic_id in pending)
            return {
                "status": "timed_out",
                "seconds": round(now - started, 1),
                "pending": unfinished,
            }, window
        time.sleep(MAINTENANCE_POLL_SECONDS)


def memory_text(memory: dict[str, Any]) -> str:
    """管理接口返回的一条记忆交给评测的文本：标题、摘要与正文。"""
    return f"{memory['title']}\n{memory['summary']}\n{memory['content']}"


def usage_records(run_dir: Path) -> list[dict[str, Any]]:
    """试验实例调用模型的用量，取自运行时事件：一个事件中的一个模型一条。

    每条有 ``part``（``generation`` 是生成任务的终态，``maintenance`` 是话题维护的结局，
    ``routing`` 是话题路由）、``model``、``timestamp``（UTC）、``calls``、``prompt_tokens``、
    ``cached_prompt_tokens`` 与 ``output_tokens``。路由的用量不带模型标识，``model`` 记为
    ``ROUTING_MODEL``。失败的生成任务与维护同样带着失败之前的用量。精确的花费以提供商的账单为准。
    """
    records: list[dict[str, Any]] = []
    for path in sorted((data_root(run_dir) / "logs").glob("runtime-events.jsonl*")):
        for line in path.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            event_type, data = event.get("event_type", ""), event.get("data") or {}
            if event_type in USAGE_PARTS and data.get("model_usage"):
                usage_by_model = data["model_usage"]
                part = USAGE_PARTS[event_type]
            elif event_type == ROUTING_EVENT and data.get("topic_routing_usage"):
                usage_by_model = {ROUTING_MODEL: {"calls": 1, **data["topic_routing_usage"]}}
                part = "routing"
            else:
                continue
            for model, totals in usage_by_model.items():
                records.append(
                    {
                        "part": part,
                        "model": model,
                        "timestamp": event["timestamp"],
                        "calls": totals.get("calls", 1),
                        "prompt_tokens": totals["prompt_tokens"],
                        "cached_prompt_tokens": totals["cached_prompt_tokens"],
                        "output_tokens": totals["total_tokens"] - totals["prompt_tokens"],
                    }
                )
    return records


def is_running(spec: TrialSpec) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        return probe.connect_ex(("127.0.0.1", spec.backend_port)) == 0


# ---------------------------------------------------------------- cli


def parse_ports(text: str) -> tuple[int, int, int]:
    parts = [int(part) for part in text.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("端口写成 后端,Qdrant HTTP,Qdrant gRPC")
    return parts[0], parts[1], parts[2]


def spec_from_args(
    args: argparse.Namespace, users: list[str], *, history_import: bool = False
) -> TrialSpec:
    """用于历史导入时 Agent 固定为 Claude Code 与 Codex 的缺省 Agent，不能另外指定。"""
    if history_import and args.agent_id is not None:
        raise TrialInstanceError(
            "用于历史导入的实例固定允许 claude_code 与 codex，不接受 --agent-id"
        )
    agent_ids: tuple[str, ...]
    if history_import:
        agent_ids = HISTORY_IMPORT_AGENT_IDS
    else:
        agent_ids = (args.agent_id or DEFAULT_AGENT_ID,)
    backend, qdrant_http, qdrant_grpc = args.ports
    return TrialSpec(
        users=tuple(users),
        agent_ids=agent_ids,
        history_import=history_import,
        settle_mode=args.settle_mode,
        generation_model=args.generation_model,
        language=args.language,
        backend_port=backend,
        qdrant_http_port=qdrant_http,
        qdrant_grpc_port=qdrant_grpc,
        log_level=args.log_level,
    )


def add_spec_arguments(parser: argparse.ArgumentParser) -> None:
    """试验实例规格的参数；评测脚本的 ``run`` 也用同一组参数。"""
    parser.add_argument(
        "--agent-id", default=None, help=f"导入时声明的 Agent（缺省为 {DEFAULT_AGENT_ID}）"
    )
    parser.add_argument("--settle-mode", choices=["one_shot", "librarian"], default="one_shot")
    parser.add_argument(
        "--generation-model", default="deepseek-chat", help="models.yaml 中的模型 id"
    )
    parser.add_argument("--language", choices=["zh", "en"], default="en")
    parser.add_argument(
        "--ports", type=parse_ports, default=DEFAULT_PORTS, help="后端,Qdrant HTTP,Qdrant gRPC"
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="后端日志级别",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="建立、运行与删除隔离的试验实例")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("create", help="建立运行目录与数据根")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--users", required=True, help="逗号分隔的用户 id，每个用户一个 Workspace")
    p.add_argument(
        "--history-import",
        action="store_true",
        help="用于历史导入：关闭记忆提取、不按停下写进展记录与沉淀，允许 claude_code 与 codex",
    )
    add_spec_arguments(p)
    for name, text in (
        ("serve", "在前台运行实例"),
        ("stop", "请正在运行的实例退出"),
        ("status", "打印规格与运行状态"),
        ("delete", "删除运行目录"),
    ):
        commands.add_parser(name, help=text).add_argument("run_dir", type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "create":
            spec = spec_from_args(args, args.users.split(","), history_import=args.history_import)
            create(args.run_dir, spec)
            print(f"created {data_root(args.run_dir)}")
        elif args.command == "serve":
            serve(args.run_dir)
        elif args.command == "stop":
            (args.run_dir / STOP_FILE).touch()
        elif args.command == "status":
            spec = load_spec(args.run_dir)
            print(json.dumps({**asdict(spec), "running": is_running(spec)}, indent=2))
        elif args.command == "delete":
            if is_running(load_spec(args.run_dir)):
                raise TrialInstanceError("实例还在运行，先 stop")
            shutil.rmtree(args.run_dir)
    except TrialInstanceError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
