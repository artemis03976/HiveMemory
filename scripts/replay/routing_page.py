"""话题路由回放的网页：选一条轨迹，按时间线逐轮看话题池、会话上下文与话题的增长。

``routing.py view`` 组装数据后调用这里写出一个独立的 html：数据写在页面里，不联网、不需要服务，
直接用浏览器打开。页面上方切换轨迹与轮次，左边是这一轮之后的话题池，右边是这一轮与路由当时看到的
会话上下文，下方每个话题一行，画出每一轮落进哪个话题（颜色表示会话）以及话题从建立到退役的增长。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_view_page(path: Path, data: dict[str, Any]) -> None:
    # 数据里有对话原文，可能含有 ``</script>``；转义 ``</`` 免得提前结束脚本。
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(PAGE.replace("__DATA__", payload), encoding="utf-8")


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>话题路由的轨迹回放</title>
<style>
  html { color-scheme: light; }
  * { box-sizing: border-box; }
  body { margin: 0; font: 13px/1.5 system-ui, "Microsoft YaHei", sans-serif; color: #222; background: #fff; }
  header { position: sticky; top: 0; z-index: 2; background: #faf9fd; border-bottom: 1px solid #ddd; padding: 8px 16px; display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: center; }
  header h1 { font-size: 15px; margin: 0; }
  header input[type=range] { width: 320px; }
  header button { padding: 2px 10px; }
  .stats { color: #666; }
  main { display: grid; grid-template-columns: minmax(320px, 2fr) 3fr; gap: 16px; padding: 12px 16px; height: 56vh; }
  section { overflow-y: auto; border: 1px solid #e3e1ea; border-radius: 6px; padding: 10px 12px; }
  h2 { font-size: 14px; margin: 0 0 8px; }
  .topic { border: 1px solid #e3e1ea; border-radius: 6px; padding: 6px 8px; margin-bottom: 8px; }
  .topic.hit { border-color: #5b3fa8; box-shadow: 0 0 0 2px #e2dafa; }
  .topic .name { font-weight: 600; }
  .topic .summary { color: #444; }
  .topic .meta, .retired { color: #666; font-size: 12px; }
  .badge { display: inline-block; margin-left: 6px; padding: 0 6px; border-radius: 4px; font-size: 12px; color: #fff; background: #5b3fa8; }
  .badge.new { background: #c0392b; }
  .conv { display: inline-block; padding: 0 6px; margin: 2px 4px 0 0; border-radius: 9px; color: #fff; font-size: 12px; }
  .retired { margin: 2px 0; }
  .field { margin: 6px 0; }
  .label { color: #666; }
  .text { white-space: pre-wrap; overflow-wrap: anywhere; background: #f7f6fa; border-radius: 4px; padding: 6px 8px; margin-top: 2px; max-height: 14em; overflow-y: auto; }
  .context { border-top: 1px dashed #ddd; padding-top: 6px; margin-top: 6px; }
  .context .text { max-height: 6em; }
  #chart { padding: 0 16px 16px; }
  #chart svg { display: block; }
  .legend { margin: 4px 0 8px; }
  circle { cursor: pointer; }
</style>
</head>
<body>
<header>
  <h1>话题路由的轨迹回放</h1>
  <label>轨迹 <select id="trajectory"></select></label>
  <button id="prev">◀</button>
  <input id="slider" type="range" min="0" value="0">
  <button id="next">▶</button>
  <span id="position"></span>
  <span class="stats" id="stats"></span>
</header>
<main>
  <section id="pool"></section>
  <section id="turn"></section>
</main>
<div id="chart"></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById("data").textContent);
const COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
  "#bcbd22", "#17becf", "#393b79", "#ad494a", "#637939", "#8c6d31", "#7b4173", "#3182bd", "#e6550d",
  "#31a354", "#756bb1", "#636363"];
const SEQUENCE = DATA.sequence;
const SEQ_OF = Object.fromEntries(SEQUENCE.map((entry, seq) => [entry.block_id, seq]));
const PATHS = {router: "模型选出", fallback: "兜底", empty_message: "空消息规则"};
let steps = [], topics = [], current = 0;

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value; else node.setAttribute(key, value);
  }
  for (const child of children) node.append(child);
  return node;
}

function convChip(number) {
  const chip = el("span", {class: "conv"}, `会话 ${number}`);
  chip.style.background = COLORS[(number - 1) % COLORS.length];
  return chip;
}

// 一条轨迹的话题：建立在第几轮、在第几轮退役（那一轮之前离开）、收到哪些轮次。
function buildTopics(trajectory) {
  const built = [];
  trajectory.forEach((step, seq) => {
    if (step.created) built.push({number: step.topic, title: step.title, summary: step.summary, created: seq, retired: null, turns: []});
    for (const number of step.retired) built[number - 1].retired = seq;
    built[step.topic - 1].turns.push(seq);
  });
  return built;
}

function summarize(trajectory) {
  const previous = {};
  let switches = 0;
  trajectory.forEach((step, seq) => {
    const conversation = SEQUENCE[seq].conversation;
    if (conversation in previous && previous[conversation] !== step.topic) switches += 1;
    previous[conversation] = step.topic;
  });
  const untitled = topics.filter(topic => topic.title === "新建话题").length;
  const retired = topics.filter(topic => topic.retired !== null).length;
  const fallback = trajectory.filter(step => step.path === "fallback").length;
  return `建了 ${topics.length} 个话题（无标题 ${untitled}），退役 ${retired} 个；会话内换话题 ${switches} 次；兜底 ${fallback} 次`;
}

function turnsUpTo(topic, seq) { return topic.turns.filter(turn => turn <= seq); }

function topicName(number) { return `#${number} ${topics[number - 1].title}`; }

function renderPool() {
  const pool = document.getElementById("pool");
  const step = steps[current];
  const resident = topics
    .filter(topic => topic.created <= current && (topic.retired === null || topic.retired > current))
    .sort((a, b) => Math.max(...turnsUpTo(b, current)) - Math.max(...turnsUpTo(a, current)));
  pool.replaceChildren(el("h2", {}, `话题池（第 ${current + 1} 轮之后，${resident.length} 个，最近写入的在前）`));
  for (const topic of resident) {
    const seen = turnsUpTo(topic, current);
    const counts = {};
    for (const seq of seen) counts[SEQUENCE[seq].conversation] = (counts[SEQUENCE[seq].conversation] || 0) + 1;
    const name = el("div", {class: "name"}, topicName(topic.number));
    if (step.topic === topic.number) name.append(el("span", {class: "badge"}, "本轮落入"));
    if (topic.created === current) name.append(el("span", {class: "badge new"}, "本轮新建"));
    const conversations = el("div", {});
    for (const [conversation, count] of Object.entries(counts)) {
      conversations.append(convChip(Number(conversation)), `×${count} `);
    }
    const createdAt = DATA.turns[SEQUENCE[topic.created].block_id].time;
    pool.append(el("div", {class: "topic" + (step.topic === topic.number ? " hit" : "")},
      name,
      el("div", {class: "summary"}, topic.summary || "（无摘要）"),
      el("div", {class: "meta"}, `已收 ${seen.length} 轮（最终 ${topic.turns.length} 轮）· 建于第 ${topic.created + 1} 轮 ${createdAt}`),
      conversations));
  }
  const gone = topics.filter(topic => topic.retired !== null && topic.retired <= current).reverse();
  if (gone.length) {
    pool.append(el("h2", {style: "margin-top: 12px"}, `已退役（${gone.length} 个，最近的在前）`));
    for (const topic of gone) {
      pool.append(el("div", {class: "retired"}, `${topicName(topic.number)} · ${topic.turns.length} 轮 · 第 ${topic.retired + 1} 轮时退役`));
    }
  }
}

function textBlock(label, value) {
  return el("div", {class: "field"}, el("span", {class: "label"}, label), el("div", {class: "text"}, value || "（空）"));
}

function sameConversation(direction) {
  const conversation = SEQUENCE[current].conversation;
  for (let seq = current + direction; seq >= 0 && seq < SEQUENCE.length; seq += direction) {
    if (SEQUENCE[seq].conversation === conversation) return show(seq);
  }
}

function renderTurn() {
  const panel = document.getElementById("turn");
  const step = steps[current];
  const entry = SEQUENCE[current];
  const turn = DATA.turns[entry.block_id];
  const how = step.path === "fallback" ? `兜底（${step.error}）` : PATHS[step.path];
  const landed = el("div", {class: "field"}, el("span", {class: "label"}, "落进："), topicName(step.topic));
  if (step.created) landed.append(el("span", {class: "badge new"}, "新建"));
  if (step.retired.length) landed.append(el("span", {class: "label"}, `　这一步退役：${step.retired.map(topicName).join("、")}`));
  const previousButton = el("button", {}, "本会话上一轮");
  const nextButton = el("button", {}, "本会话下一轮");
  previousButton.addEventListener("click", () => sameConversation(-1));
  nextButton.addEventListener("click", () => sameConversation(1));
  panel.replaceChildren(
    el("h2", {}, `第 ${current + 1} 轮 · ${turn.time} · `, convChip(entry.conversation), ` ${entry.agent}　`, previousButton, " ", nextButton),
    el("div", {class: "field"}, el("span", {class: "label"}, "怎样确定："), how),
    landed,
    textBlock("用户消息", turn.user),
    textBlock("回复", turn.reply));
  const context = el("div", {class: "context"}, el("h2", {}, `路由看到的会话上下文（同一会话之前 ${entry.context.length} 轮）`));
  for (const blockId of entry.context) {
    const seq = SEQ_OF[blockId];
    const where = seq === undefined ? "窗口之前，不在这条轨迹里" : `第 ${seq + 1} 轮，在 ${topicName(steps[seq].topic)}`;
    const item = DATA.turns[blockId];
    context.append(el("div", {class: "field"}, el("span", {class: "label"}, `${item.time} · ${where}`),
      el("div", {class: "text"}, item.user || "（空消息）")));
  }
  panel.append(context);
}

function renderChart() {
  const container = document.getElementById("chart");
  const width = Math.max(container.clientWidth - 32, 600);
  const labelWidth = 240, lane = 16, top = 34;
  const plot = width - labelWidth - 10;
  const slot = plot / SEQUENCE.length;
  const x = seq => labelWidth + (seq + 0.5) * slot;
  const height = top + topics.length * lane + 8;
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("width", width);
  svg.setAttribute("height", height);
  const add = (parent, tag, attrs, text) => {
    const node = document.createElementNS(ns, tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    parent.append(node);
    return node;
  };
  let day = null;
  SEQUENCE.forEach((entry, seq) => {
    const today = DATA.turns[entry.block_id].time.slice(0, 5);
    if (today === day) return;
    day = today;
    const left = x(seq) - slot / 2;
    add(svg, "line", {x1: left, x2: left, y1: 14, y2: height, stroke: "#ccc", "stroke-dasharray": "3 3"});
    add(svg, "text", {x: left + 3, y: 12, fill: "#666", "font-size": 11}, day);
  });
  add(svg, "line", {x1: x(current), x2: x(current), y1: 18, y2: height, stroke: "#5b3fa8", "stroke-width": 1.5});
  topics.forEach((topic, index) => {
    const y = top + index * lane + lane / 2;
    const end = topic.retired === null ? SEQUENCE.length - 1 : topic.retired;
    const gone = topic.retired !== null && topic.retired <= current;
    const label = add(svg, "text", {x: 4, y: y + 4, "font-size": 11, fill: gone ? "#aaa" : "#222"}, topicName(topic.number).slice(0, 22));
    add(label, "title", {}, topicName(topic.number));
    add(svg, "line", {x1: x(topic.created), x2: x(end), y1: y, y2: y, stroke: "#ddd", "stroke-width": 2});
    for (const seq of topic.turns) {
      const dot = add(svg, "circle", {cx: x(seq), cy: y, r: seq === current ? 5 : 3,
        fill: COLORS[(SEQUENCE[seq].conversation - 1) % COLORS.length],
        opacity: seq <= current ? 1 : 0.25, stroke: seq === current ? "#000" : "none"});
      dot.addEventListener("click", () => show(seq));
    }
  });
  const legend = el("div", {class: "legend"}, el("span", {class: "label"}, "话题的增长（每行一个话题，点是落进它的轮次，颜色表示会话；点一下跳到那一轮）："));
  const conversations = [...new Set(SEQUENCE.map(entry => entry.conversation))].sort((a, b) => a - b);
  for (const conversation of conversations) legend.append(convChip(conversation));
  container.replaceChildren(legend, svg);
}

function show(seq) {
  current = Math.max(0, Math.min(SEQUENCE.length - 1, seq));
  document.getElementById("slider").value = current;
  document.getElementById("position").textContent = `第 ${current + 1} / ${SEQUENCE.length} 轮 · ${DATA.turns[SEQUENCE[current].block_id].time}`;
  renderPool();
  renderTurn();
  renderChart();
}

function selectTrajectory(name) {
  steps = DATA.trajectories[name];
  topics = buildTopics(steps);
  document.getElementById("stats").textContent = summarize(steps);
  show(current);
}

const select = document.getElementById("trajectory");
for (const name of Object.keys(DATA.trajectories)) select.append(el("option", {value: name}, name));
select.addEventListener("change", () => selectTrajectory(select.value));
const slider = document.getElementById("slider");
slider.max = SEQUENCE.length - 1;
slider.addEventListener("input", () => show(Number(slider.value)));
document.getElementById("prev").addEventListener("click", () => show(current - 1));
document.getElementById("next").addEventListener("click", () => show(current + 1));
document.addEventListener("keydown", event => {
  if (event.target.tagName === "SELECT") return;
  if (event.key === "ArrowLeft") show(current - 1);
  else if (event.key === "ArrowRight") show(current + 1);
  else if (event.key === "Home") show(0);
  else if (event.key === "End") show(SEQUENCE.length - 1);
});
window.addEventListener("resize", renderChart);
selectTrajectory(select.value);
</script>
</body>
</html>
"""
