"""HiveMemory 的评测：开发时检验记忆机制用的代码，不属于产品。

- 基座：``common``（文件读写、代码版本与并发）、``models``（按开发配置解析模型）、
  ``runtime_events``（读运行时事件文件）、``instance``（试验实例与驱动它的 HTTP 请求）、
  ``judge``（评判模型的调用）；
- ``eval``：评测——各评测集的适配与历史会话记录导入，都驱动试验实例。

``eval`` 只依赖基座。本包可以导入 ``hivememory``，``hivememory`` 不导入本包；桌面安装包只带
``hivememory``，不带本包。启动入口在仓库的 ``scripts/eval/`` 下，只调用这里各模块的 ``main``。
"""
