"""任务进程：注册入口、进程表（唯一的进程注册表）、进程状态容器与四阶段编排骨架。

三个角色按“谁持有什么”划分：注册入口（``service`` 的
``TaskProcessService``）只管理进程的生命周期，并为每个进程创建它自己的
进程 task；每次任务请求创建一个状态容器 ``TaskProcess``（``task_process``），
只持有本进程的进程记录、任务参数、工作集、线程表、进程 task 与输出通道；
所有进程共用的执行器 ``TaskProcessRunner``（``runner``）持有编排依赖，在
进程 task 中依次处理 Gateway 决策、CPU 分配、Actor 执行和会话写回。
阶段产出写入输出通道，由流式交付订阅（``outputs``）。进程表是
进程内共享设施，以 ``process_id`` 为键登记任务
进程，进程记录经进程取得；取消请求经注册入口的 root 授权。
``chat.run.*`` 观测事件由领域 emitter（``events``）投影。工作集登记本轮实际使用的附件和租借，
进程关闭时释放。执行线程只经线程管理（``threads``）派生、结束与解析。workspace 中
``process`` 以外的模块不得导入本子包。
"""

from hivememory.workspace.process.allocation import CPUAllocator
from hivememory.workspace.process.runner import TaskProcessRunner
from hivememory.workspace.process.service import TaskProcessService
from hivememory.workspace.process.table import (
    CancelResult,
    ProcessOutcome,
    ProcessPhase,
    ProcessRecord,
    ProcessTable,
    StopResult,
)
from hivememory.workspace.process.working_set import ProcessWorkingSet

__all__ = [
    "CPUAllocator",
    "CancelResult",
    "ProcessOutcome",
    "ProcessPhase",
    "ProcessRecord",
    "ProcessTable",
    "ProcessWorkingSet",
    "StopResult",
    "TaskProcessRunner",
    "TaskProcessService",
]
