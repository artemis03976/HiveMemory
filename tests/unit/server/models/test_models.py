"""通用响应模型。"""

from hivememory.server.models.common import HealthResponse


class TestCommonModels:
    def test_health_response(self):
        from hivememory import __version__

        h = HealthResponse()
        assert h.status == "ok"
        assert h.version == __version__
