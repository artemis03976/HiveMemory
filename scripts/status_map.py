"""从 docs 目录推出项目状态的快照，并检查 plans 目录的写法。

状态图的每一行都由这里从文档推出，不手写：plans 目录中每份文档的状态与阻塞问题、ideas 与
todo 目录中的条目、归档索引中最近完成的几项，以及代码版本与当前开发版本。同步时以快照整体
覆盖状态图的数据，快照里没有的行就是要删除的行；文档一改，状态图就跟着改，不会漂移。

子命令：

- ``check``：检查 plans 目录的写法与三个目录的索引，有问题时逐条列出并以非零状态退出；
- ``snapshot``：打印按集合分组的快照（JSON）；
- ``diff --current DIR --out-dir DIR``：与导出的现有数据逐行比较，为新增或变化的行各写一份
  JSON，打印要执行的写入与删除。

``snapshot`` 与 ``diff`` 先做 ``check``，写法有问题时不产出快照：推不准的状态不如不同步。
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS = REPO_ROOT / "docs"

PLAN_STATUSES = ("draft", "planned", "active")
IDEA_HORIZONS = ("candidate", "long-term")
RECENT_DONE = 5

CODE = r"[a-z0-9]+(?:-[a-z0-9]+)*"
BLOCKING_SECTION = re.compile(r"^## (?:\d+\. )?阻塞问题[ \t]*\n(.*?)(?=^## |\Z)", re.M | re.S)
QUESTION = re.compile(rf"^### ({CODE})：(.+)$", re.M)
REFERENCE = re.compile(rf"^- ({CODE})：见\[[^\]]*\]\(([^)#\s]+)[^)]*\)", re.M)
INDEX_ENTRY = re.compile(r"\[([^\]]+)\]\(\./([\w.-]+)\.md\)(?:：|\s*\|\s*)([^|\n]*)")
FENCED = re.compile(r"^```.*?^```", re.M | re.S)
DONE_ENTRY = re.compile(r"^- (.+?)：(\d{4}-\d{2}-\d{2})，(.*)$")
MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
DEV_VERSION = re.compile(r"^#{2,3} [\d.]+ (v\d+\.\d+\.\d+)：.*（Current Development）", re.M)


@dataclass
class PlanDoc:
    stem: str
    fields: dict[str, str]
    has_blocking_section: bool
    questions: list[tuple[str, str]]
    references: list[tuple[str, str]]

    @property
    def status(self) -> str:
        return self.fields.get("status", "")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def frontmatter(text: str) -> dict[str, str]:
    """frontmatter 中的标量字段；列表字段用不到，略过。"""
    if not text.startswith("---\n"):
        return {}
    block = text[4 : text.index("\n---", 4)]
    fields: dict[str, str] = {}
    for line in block.splitlines():
        key, sep, value = line.partition(":")
        if sep and key and not key.startswith((" ", "-")):
            fields[key.strip()] = value.strip()
    return fields


def documents(directory: Path) -> list[Path]:
    return sorted(path for path in directory.glob("*.md") if path.name != "README.md")


def index_entries(directory: Path) -> dict[str, tuple[str, str]]:
    """目录索引中列出的条目：文件名 → (显示名, 简述)。规则一节与代码块中的示例不算条目。"""
    text = _read(directory / "README.md").split("\n## 规则")[0]
    text = FENCED.sub("", text)
    entries: dict[str, tuple[str, str]] = {}
    for name, stem, summary in INDEX_ENTRY.findall(text):
        entries[stem] = (name, summary.strip().rstrip("；。 "))
    return entries


def read_plans() -> list[PlanDoc]:
    plans = []
    for path in documents(DOCS / "plans"):
        text = _read(path)
        section = BLOCKING_SECTION.search(text)
        body = FENCED.sub("", section.group(1)) if section else ""
        plans.append(
            PlanDoc(
                stem=path.stem,
                fields=frontmatter(text),
                has_blocking_section=section is not None,
                questions=QUESTION.findall(body),
                references=REFERENCE.findall(body),
            )
        )
    return plans


def check(plans: list[PlanDoc]) -> list[str]:
    errors: list[str] = []
    homes: dict[str, str] = {}
    for plan in plans:
        if plan.status not in PLAN_STATUSES:
            errors.append(
                f"{plan.stem}: status 只能是 {'、'.join(PLAN_STATUSES)}，现在是 {plan.status!r}"
            )
        if plan.status == "draft" and not plan.has_blocking_section:
            errors.append(f"{plan.stem}: 未成型的文档要有“阻塞问题”一节，没有问题时写“没有”")
        if plan.status in ("planned", "active") and (plan.questions or plan.references):
            errors.append(f"{plan.stem}: 已成型或实施中的文档不能还有阻塞问题")
        for code, _ in plan.questions:
            if code in homes:
                errors.append(f"{plan.stem}: 问题代号 {code} 已在 {homes[code]} 中写过全文")
            homes.setdefault(code, plan.stem)
    for plan in plans:
        for code, link in plan.references:
            home = homes.get(code)
            if home is None:
                errors.append(f"{plan.stem}: 引用的问题代号 {code} 不存在")
            elif home == plan.stem:
                errors.append(f"{plan.stem}: 问题 {code} 的全文就在本文，不必再引用")
            elif Path(link).name != f"{home}.md":
                errors.append(f"{plan.stem}: 问题 {code} 的引用应链接到 {home}，现在链接到 {link}")
    active = [plan.stem for plan in plans if plan.status == "active"]
    if len(active) > 1:
        errors.append(f"同时有 {len(active)} 份文档在实施中：{'、'.join(active)}")

    for directory in ("plans", "ideas", "todo"):
        files = {path.stem for path in documents(DOCS / directory)}
        listed = set(index_entries(DOCS / directory))
        for stem in sorted(files - listed):
            errors.append(f"{directory}/README: 没有列出 {stem}")
        for stem in sorted(listed - files):
            errors.append(f"{directory}/README: 列出的 {stem} 不存在")
    for path in documents(DOCS / "ideas"):
        horizon = frontmatter(_read(path)).get("horizon", "")
        if horizon not in IDEA_HORIZONS:
            errors.append(
                f"ideas/{path.stem}: horizon 只能是 {'、'.join(IDEA_HORIZONS)}，现在是 {horizon!r}"
            )
    return errors


def recent_done() -> dict[str, dict[str, str]]:
    """归档索引中最近完成的几项。收尾审计不算一项工作，删除的条目不算完成。"""
    entries: list[tuple[str, int, str, str]] = []
    section = ""
    for line in _read(DOCS / "archive" / "plans" / "README.md").splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
            continue
        match = DONE_ENTRY.match(line)
        if match is None or section == "删除的计划" or "收尾审计" in match.group(1):
            continue
        title = MARKDOWN_LINK.sub(r"\1", match.group(1)).split("：")[0]
        name = f"{section}：{title}" if section.startswith("v") else title
        pr = re.search(r"PR #(\d+)", match.group(3))
        entries.append((match.group(2), int(pr.group(1)) if pr else 0, name, section))
    entries.sort(reverse=True)
    rows: dict[str, dict[str, str]] = {}
    for done_on, pr, name, _ in entries[:RECENT_DONE]:
        doc_id = f"done-pr-{pr}" if pr else f"done-{done_on}-{len(rows)}"
        summary = f"{done_on} 完成，PR #{pr}" if pr else f"{done_on} 完成"
        rows[doc_id] = {"name": name, "status": "done", "summary": summary, "date": done_on}
    return rows


def meta(plans: list[PlanDoc], names: dict[str, tuple[str, str]]) -> dict[str, str]:
    version = re.search(
        r'__version__ = "([^"]+)"', _read(REPO_ROOT / "src" / "hivememory" / "_version.py")
    )
    dev = DEV_VERSION.search(_read(DOCS / "ROADMAP.md"))
    branch = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True
    ).stdout.strip()
    active = [names[p.stem][0] for p in plans if p.status == "active"]
    planned = [names[p.stem][0] for p in plans if p.status == "planned"]
    if active:
        dev_status, next_note = "实施中", active[0]
    elif planned:
        dev_status, next_note = "有成型的计划", "已成型：" + "、".join(planned)
    else:
        dev_status, next_note = "设计中", "没有成型的计划"
    return {
        "codeVersion": version.group(1) if version else "",
        "devVersion": dev.group(1) if dev else "",
        "devStatus": dev_status,
        "nextNote": next_note,
        "branch": branch,
        "updatedAt": date.today().isoformat(),
    }


def snapshot(plans: list[PlanDoc]) -> dict[str, dict[str, dict[str, object]]]:
    names = index_entries(DOCS / "plans")
    plan_rows: dict[str, dict[str, object]] = {}
    for plan in plans:
        name, summary = names[plan.stem]
        row: dict[str, object] = {
            "name": name,
            "status": plan.status,
            "summary": summary,
            "file": f"docs/plans/{plan.stem}.md",
        }
        if plan.fields.get("target"):
            row["target"] = plan.fields["target"]
        plan_rows[plan.stem] = row
    plan_rows.update(recent_done())

    # 一个问题阻塞写着它全文的那份，以及每一份引用它的。
    blocked: dict[str, list[str]] = {}
    for plan in plans:
        for code, _ in plan.questions:
            blocked[code] = [plan.stem]
    for plan in plans:
        for code, _ in plan.references:
            blocked[code].append(plan.stem)
    questions: dict[str, dict[str, object]] = {}
    for plan in plans:
        for code, title in plan.questions:
            questions[code] = {
                "code": code,
                "title": title,
                "home": plan.stem,
                "plans": blocked[code],
                "file": f"docs/plans/{plan.stem}.md",
            }

    idea_names = index_entries(DOCS / "ideas")
    ideas: dict[str, dict[str, object]] = {}
    for path in documents(DOCS / "ideas"):
        text = _read(path)
        ideas[path.stem] = {
            "name": idea_names[path.stem][0],
            "horizon": frontmatter(text)["horizon"],
            "lines": text.count("\n"),
            "file": f"docs/ideas/{path.name}",
        }

    todo_names = index_entries(DOCS / "todo")
    todos: dict[str, dict[str, object]] = {}
    for path in documents(DOCS / "todo"):
        todos[path.stem] = {
            "title": todo_names[path.stem][0],
            "owner": frontmatter(_read(path)).get("owner", ""),
            "file": f"docs/todo/{path.name}",
        }

    return {
        "meta": {"status": meta(plans, names)},
        "plans": plan_rows,
        "questions": questions,
        "ideas": ideas,
        "todos": todos,
    }


def diff(snap: dict[str, dict[str, dict[str, object]]], current: Path, out_dir: Path) -> list[dict]:
    """逐行比较快照与导出的现有数据：变化或新增的行写成一份 JSON 供整行覆盖，多出的行删除。"""
    writes: list[dict] = []
    for collection, rows in snap.items():
        existing = {
            path.stem: json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((current / collection).glob("*.json"))
        }
        for doc_id, data in rows.items():
            if existing.get(doc_id) == data:
                continue
            target = out_dir / collection / f"{doc_id}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            writes.append(
                {
                    "op": "set",
                    "collection": collection,
                    "doc_id": doc_id,
                    "file_path": str(target),
                    "exists": doc_id in existing,
                }
            )
        for doc_id in sorted(existing.keys() - rows.keys()):
            writes.append(
                {"op": "delete", "collection": collection, "doc_id": doc_id, "exists": True}
            )
    return writes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    sub.add_parser("snapshot")
    diff_parser = sub.add_parser("diff")
    diff_parser.add_argument(
        "--current", type=Path, required=True, help="导出的现有数据，每个集合一个目录"
    )
    diff_parser.add_argument("--out-dir", type=Path, required=True, help="写出变化行的目录")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

    plans = read_plans()
    errors = check(plans)
    for error in errors:
        print(error, file=sys.stderr)
    if errors or args.command == "check":
        return 1 if errors else 0

    snap = snapshot(plans)
    result: object = snap if args.command == "snapshot" else diff(snap, args.current, args.out_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
