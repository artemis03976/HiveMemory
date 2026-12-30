"""状态图允许在实施中登记阻塞问题，成型前须解决本地与共有问题。"""

from pathlib import Path

import pytest

from scripts import status_map

LOCAL = "### local：何时接纳"
SHARED = "- shared：见[来源](./source.md)"
BLOCKED = ["work: 标为 planned 前须解决阻塞问题"]


@pytest.mark.parametrize(
    ("status", "blockers", "expected"),
    [
        ("active", f"{LOCAL}\n{SHARED}", []),
        ("planned", LOCAL, BLOCKED),
        ("planned", SHARED, BLOCKED),
        ("planned", "没有", []),
    ],
)
def test_check_open_questions_by_plan_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str, blockers: str, expected: list[str]
) -> None:
    monkeypatch.setattr(status_map, "DOCS", tmp_path)
    for directory in ("ideas", "todo"):
        (tmp_path / directory).mkdir()
        (tmp_path / directory / "README.md").touch()
    plans = tmp_path / "plans"
    plans.mkdir()
    (plans / "README.md").write_text(
        "[来源](./source.md)：甲\n[工作](./work.md)：乙", encoding="utf-8"
    )
    (plans / "source.md").write_text(
        "---\nstatus: draft\n---\n## 阻塞问题\n### shared：谁接纳", encoding="utf-8"
    )
    (plans / "work.md").write_text(
        f"---\nstatus: {status}\n---\n## 阻塞问题\n{blockers}", encoding="utf-8"
    )

    assert status_map.check(status_map.read_plans()) == expected
