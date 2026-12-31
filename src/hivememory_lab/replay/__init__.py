"""离线回放：在 Lab 自行装配的独立 Patchouli 上重放已有的数据，库都放在调用方指定的实验目录里。

不启动后端、Workspace 或 Alice，不读写日常实例的存储。``sample`` 转换旧样本，``experiment``
管理实验目录、清单与独立装配，``cli`` 是命令共用的输出；``topics`` 导入与回查原文，``short_term``
查看短期进展的划分。
"""
