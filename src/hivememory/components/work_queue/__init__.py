"""进程内的类型化工作队列：消费者主动领取，按键保序、异键轮转。

队列只负责调度：容量、哪个键的首项可取、何时再试，以及整批提交、轮转、唤醒、撤下、整体等待和关闭。
是否接纳、工作之间的先后、启动几个消费者和失败后的处置都由持有队列的一方决定。
"""

from hivememory.components.work_queue.queue import (
    Work,
    WorkQueue,
    WorkQueueCapacityError,
    WorkQueueClosedError,
)

__all__ = ["Work", "WorkQueue", "WorkQueueCapacityError", "WorkQueueClosedError"]
