"""通用 Response 模型"""

from pydantic import BaseModel

from hivememory._version import __version__


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = __version__
