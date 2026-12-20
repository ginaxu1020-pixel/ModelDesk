"""A dependency-free, static HTML report. All textual data is escaped."""

import html
import json
import re
from pathlib import Path

from trace_parser import TOKEN_FIELDS, items, mapping, number, safe_url

TEMPLATE = Path(__file__).parent / "templates/report.html"
STATUS = {"success": "成功", "partial": "部分完成", "failed": "失败", "timeout": "超时", "unknown": "未确认"}
INLINE = re.compile(r"(?P<code>`[^`\n]+`)|(?P<link>!?\[[^\]\n]+\]\([^\s)]+\))|(?P<strong>\*\*[^*\n]+\*\*|__[^_\n]+__)|(?P<url>https://[^\s<>\]\)\"']+)")


def h(value):
    return html.escape(str(value), quote=True)


def value_text(value):
    if value is None:
        return "未记录"
    if value is True:
        return "是"
    if value is False:
        return "否"
    if isinstance(value, float):
        return f"{value:.7g}"
    if isinstance(value, (list, dict)):
        return "、".join(map(str, value)) if isinstance(value, list) and all(isinstance(v, str) for v in value) and value else json.dumps(value, ensure_ascii=False)
    return str(value)


def shown(value):
    return h(value_text(value))


def status_badge(status):
    safe = status if status in STATUS else "unknown"
    return f'<span class="status {safe}">{h(STATUS[safe])}</span>'


def link(value, label=None, official=False):
    url = safe_url(value, official=official)
    text = label if label is not None else value
    return f'<a href="{h(url)}" target="_blank" rel="noopener noreferrer">{shown(text)}</a>' if url else shown(text)


def inline(text):
    """Small escaped Markdown subset: inline code, bold, links, plain URLs."""
    fragments = []
    cursor = 0
    for match in INLINE.finditer(text):
        fragments.append(h(text[cursor:match.start()]))
        token = match.group()
        if match.lastgroup == "code":
            fragments.append(f"<code>{h(token[1:-1])}</code>")
        elif match.lastgroup == "strong":
            fragments.append(f"<strong>{h(token[2:-2])}</strong>")
        elif match.lastgroup == "link":
            label, url = token.lstrip("!")[1:-1].split("](", 1)
            fragments.append(h(label) if token.startswith("!") else link(url, label))
        else:
            url = token.rstrip(".,，。；;!?")
            fragments.append(link(url) + h(token[len(url):]))
        cursor = match.end()
    fragments.append(h(text[cursor:]))
    return "".join(fragments)


def code_block(text, language=""):
    return f'<div class="code-block"><div class="code-bar"><span>{h(language or "代码")}</span><button type="button" class="copy-code">复制</button></div><pre><code>{h(text)}</code></pre></div>'


def markdown(text):
    """Render the requested core Markdown constructs, without HTML passthrough.

    Optional markup outside the subset is preserved as literal escaped text.
    No script, image or external resource is emitted from a message.
    """
    if not isinstance(text, str) or not text:
        return '<p class="muted">未取得回答</p>'
    lines = text.splitlines()
    out = []
    i = 0
    fence_re = re.compile(r"^\s*(`{3,}|~{3,})([^\n]*)$")
    heading_re = re.compile(r"^\s*(#{1,6})\s+(.+)$")
    list_re = re.compile(r"^\s*([-+*]|\d+[.)])\s+(.+)$")

    def cells(line):
        return [part.strip().replace(r"\|", "|") for part in re.split(r"(?<!\\)\|", line.strip().strip("|"))]

    def table_start(pos):
        return pos + 1 < len(lines) and "|" in lines[pos] and "|" in lines[pos + 1] and all(re.fullmatch(r":?-{3,}:?", x) for x in cells(lines[pos + 1]))

    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        fence = fence_re.match(line)
        heading = heading_re.match(line)
        listing = list_re.match(line)
        if fence:
            marker, lang = fence.groups()
            i += 1
            code = []
            while i < len(lines) and not re.fullmatch(r"\s*" + re.escape(marker[0]) + "{" + str(len(marker)) + r",}\s*", lines[i]):
                code.append(lines[i]); i += 1
            out.append(code_block("\n".join(code), lang.strip()))
            if i < len(lines):
                i += 1
        elif heading:
            level = len(heading[1]) + 2
            level = min(level, 6)
            out.append(f"<h{level}>{inline(heading[2])}</h{level}>"); i += 1
        elif table_start(i):
            header = cells(line)
            i += 2
            table_rows = []
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                table_rows.append(cells(lines[i])); i += 1
            out.append('<div class="table-scroll"><table class="markdown-table"><thead><tr>' + "".join(f"<th>{inline(c)}</th>" for c in header) + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in row) + "</tr>" for row in table_rows) + "</tbody></table></div>")
        elif listing:
            ordered = listing[1][0].isdigit()
            kind = "ol" if ordered else "ul"
            start_number = int(listing[1][:-1]) if ordered else None
            start = f' start="{start_number}"' if ordered else ""
            parts = []
            while i < len(lines):
                entry = list_re.match(lines[i])
                if not entry or entry[1][0].isdigit() != ordered:
                    break
                parts.append(f"<li>{inline(entry[2])}</li>"); i += 1
            out.append(f"<{kind}{start}>" + "".join(parts) + f"</{kind}>")
        else:
            paragraph = [inline(line)]
            i += 1
            while i < len(lines) and lines[i].strip() and not (fence_re.match(lines[i]) or heading_re.match(lines[i]) or list_re.match(lines[i]) or table_start(i)):
                paragraph.append(inline(lines[i])); i += 1
            out.append("<p>" + "<br>".join(paragraph) + "</p>")
    return "".join(out)


def pairs(data):
    if not data:
        return '<p class="muted">未记录</p>'
    return '<dl class="pairs">' + "".join(f'<dt>{h(k)}</dt><dd>{shown(v)}</dd>' for k, v in data.items()) + '</dl>'


def collapsible(title, content, opened=False, css="", anchor=None):
    identifier = f' id="{h(anchor)}"' if anchor else ""
    return f'<details class="{h(css)}"{identifier}{" open" if opened else ""}><summary>{h(title)}</summary><div class="detail-body">{content}</div></details>'


def json_preview(data):
    if data is None:
        return '<p class="muted">未采集 / 不可用</p>'
    return code_block(json.dumps(data, ensure_ascii=False, indent=2), "脱敏 JSON")


def metric_sum(values, total):
    known = [number(v) for v in values if number(v) is not None]
    if not known:
        return "—"
    total_value = round(sum(known), 1)
    return total_value if len(known) == total else f"{total_value}（仅 {len(known)}/{total} 轮）"


def summarize(rows):
    n = len(rows)
    stats = {"success": sum(r.get("status") == "success" for r in rows), "partial": sum(r.get("status") == "partial" for r in rows),
             "failed": sum(r.get("status") not in ("success", "partial") for r in rows),
             "http_ms": metric_sum([r.get("http_ms") for r in rows], n), "server_ms": metric_sum([r.get("server_ms") for r in rows], n),
             "model_calls": metric_sum([mapping(r.get("performance")).get("count") for r in rows], n)}
    for key in ("tool_requests", "tool_executions", "duplicate_reuses", "rag_calls"):
        stats[key] = metric_sum([mapping(r.get("counts")).get(key) for r in rows], n)
    for key in TOKEN_FIELDS:
        stats[key] = metric_sum([mapping(mapping(r.get("performance")).get("tokens")).get(key) for r in rows], n)
    return stats


def coverage_text(performance):
    count = performance.get("count")
    return "；".join(f"{key}: {value if value is not None else '未知'}/{value_text(count)}" for key, value in mapping(performance.get("coverage")).items()) or "未记录"


def tool_status(tool):
    """Describe execution and declared business outcome independently."""
    success, result_success = tool.get("success"), tool.get("result_success")
    business = "成功" if result_success is True else "失败" if result_success is False else "未声明" if "result_success" in tool else "未记录"
    failure = tool.get("failure_type")
    guard_failures = {"circuit_open": "熔断拦截", "execution_busy": "执行繁忙（拦截）",
                      "execution_error": "执行异常", "connection": "执行异常（连接失败）",
                      "parameter": "参数校验失败", "permission": "权限拒绝"}
    if tool.get("timeout") is True or failure in ("timeout", "request_budget_exhausted", "shared_execution_budget_exhausted"):
        execution, css = "超时/预算耗尽", "tool-failed"
        business = "未确认"
    elif failure in guard_failures:
        execution, css = guard_failures[failure], "tool-failed"
        business = "未确认"
    elif success is False:
        execution, css = "执行异常", "tool-failed"
        business = "未确认"
    elif success is True:
        execution = "调用成功（复用，未重新执行）" if tool.get("reused") is True else "执行成功"
        css = "tool-failed" if result_success is False else "tool-success"
    else:
        execution, css = "执行状态未记录", ""
    label = f"{execution}、业务{'状态' if business in ('未声明', '未记录', '未确认') else ''}{business}"
    if tool.get("degraded") is True:
        label += " · 降级"
        if css != "tool-failed":
            css = "tool-degraded"
    if tool.get("circuit_state") == "open" and failure != "circuit_open":
        label += " · 熔断器开启"
    return label, css, execution, business


def section_tools(turn):
    tool_rows = []
    for tool in items(turn.get("tools")):
        state, state_css, execution, business = tool_status(tool)
        title = f"{tool.get('alias')} · {tool.get('agent_type')} / {tool.get('tool_name')} · {state} · {value_text(tool.get('latency_ms'))} ms"
        meta = {"模型轮次": tool.get("model_round"), "观测来源": tool.get("observation"), "执行状态": execution,
                "业务状态": business, "Trace success": tool.get("success"),
                "Trace result_success": "null（未声明）" if "result_success" in tool and tool["result_success"] is None else tool.get("result_success")}
        meta.update({key: tool[key] for key in ("cached", "cache_hit", "reranked", "reused", "timeout", "circuit_state", "failure_type", "degraded", "fallback_reason", "singleflight_shared", "retrieval_executions") if key in tool})
        links = items(tool.get("input_links"))
        association = ("已关联后续模型输入：" + "、".join(f"{x.get('call_id')}（is_error={value_text(x.get('is_error'))}）" for x in links)) if links else "未确认该结果进入后续模型输入"
        content = pairs(meta) + f'<p class="note">{h(association)}</p>' + collapsible("脱敏参数", json_preview(tool.get("parameters"))) + collapsible("脱敏工具结果（RAG 正文见检索区）", json_preview(tool.get("result")))
        tool_rows.append(collapsible(title, content, css="tool-card " + state_css, anchor=f"tool-{turn['ordinal']}-{tool.get('alias')}"))
    if tool_rows:
        return "".join(tool_rows)
    names = mapping(turn.get("agent")).get("reported_tool_names")
    return '<p class="muted">没有逐次工具记录；缺失 Trace 时无法确认实际次数。</p>' + pairs({"HTTP 已报告工具名称": names})


def section_loop(turn):
    perf = mapping(turn.get("performance"))
    steps = items(turn.get("model_steps"))
    loops = items(turn.get("loops"))
    roles = list(dict.fromkeys([s.get("agent_type") for s in steps if s.get("agent_type")] + [l.get("agent_type") for l in loops if l.get("agent_type")] + [t.get("agent_type") for t in items(turn.get("tools")) if t.get("agent_type")]))
    panels = []
    for role in roles:
        body = []
        for call in [s for s in steps if s.get("agent_type") == role]:
            next_seq = min([s["seq"] for s in steps if s.get("agent_type") == role and s["seq"] > call["seq"]] or [10**9])
            related = [t for t in items(turn.get("tools")) if t.get("agent_type") == role and t.get("model_round") == call.get("model_round") and t.get("seq") is not None and call["seq"] < t["seq"] < next_seq]
            names = [t["alias"] + " " + value_text(t.get("tool_name")) for t in related]
            buttons = "".join(f'<button type="button" class="tool-jump" data-tool="tool-{turn["ordinal"]}-{h(alias)}">查看 {h(alias)}</button>' for alias in dict.fromkeys([t["alias"] for t in related] + items(call.get("input_tools"))))
            body.append(f'<div class="event-card"><h4>模型轮次 {shown(call.get("model_round"))} · {shown(call.get("call_id"))}</h4>' + pairs({"记录序号": call.get("seq"), "阶段": call.get("stage"), "阶段已报告模型": call.get("model"), "状态": call.get("status"), "耗时 ms": call.get("latency_ms"), "停止原因": call.get("stop_reason"), "本轮工具（同角色、同轮次、事件边界）": names, "实际输入中关联的工具": call.get("input_tools"), **mapping(call.get("usage"))}) + buttons + '</div>')
        for loop in [l for l in loops if l.get("agent_type") == role]:
            body.append('<div class="event-card"><h4>Agent Loop 控制统计</h4>' + pairs(loop) + '</div>')
        for answer in [a for a in items(turn.get("agent_answers")) if a.get("agent_type") == role]:
            body.append(collapsible("独立 Agent 回答 · " + value_text(answer.get("status")), markdown(answer.get("answer"))))
        panels.append(collapsible(role + " Agent", "".join(body), opened=True, css="agent-card"))
    if not steps:
        panels.insert(0, '<p class="note">无可靠 Evidence 模型轮次，下面按 Agent / 阶段分组，不推测时间线。</p>')
    if perf.get("calls"):
        panels.append(collapsible("前台逻辑模型调用（Performance 原始顺序，非精确全局时间线）", model_table(perf["calls"])))
    return "".join(panels) or '<p class="muted">未记录 Agent Loop</p>'


def model_table(calls):
    return table(("阶段", "模型", "状态", "ms", "输入", "输出", "缓存读取", "缓存创建"),
                 [[c.get(k) for k in ("stage", "model", "status", "latency_ms", *TOKEN_FIELDS)] for c in calls])


def table(headers, rows):
    if not rows:
        return '<p class="muted">无记录</p>'
    return '<div class="table-scroll"><table><thead><tr>' + "".join(f"<th>{h(x)}</th>" for x in headers) + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{shown(x)}</td>" for x in row) + "</tr>" for row in rows) + "</tbody></table></div>"


def section_rag(turn):
    blocks = []
    for call in items(turn.get("rag")):
        title = f"{call.get('tool')} · {call.get('agent_type')} · {value_text(call.get('result_count'))} 段"
        content = pairs({"原始用户问题": turn.get("question"), "实际 Query": call.get("query"), "Top-K": call.get("top_k"), "模式": call.get("retrieval_mode"), "工具耗时 ms": call.get("latency_ms"), "缓存": call.get("cached"), "重排": call.get("reranked"), "降级": call.get("degraded"), "结果状态": call.get("success"), "证据来源": call.get("source"), "返回结果数": call.get("result_count")})
        for doc in items(call.get("documents")):
            name = f"#{value_text(doc.get('rank'))} {value_text(doc.get('title'))}"
            evidence = "已确认该片段进入关联模型工具输入" if doc.get("in_model_input") is True else "未确认该片段进入模型工具输入"
            details = pairs({"章节路径": doc.get("section_path"), "Chunk ID": doc.get("chunk_id"), "文档 ID": doc.get("source_document_id"), "RRF": doc.get("rrf_score"), "召回分支": doc.get("branches")})
            details += f'<p class="note">{h(evidence)}</p><p>{link(doc.get("source_url"), "打开官方文档", official=True) if doc.get("source_url") else "未记录合法官方 URL"}</p>'
            details += collapsible("脱敏证据正文", markdown(doc.get("content")))
            content += collapsible(name, details, css="source-card")
        blocks.append(collapsible(title, content, opened=True))
    links = items(turn.get("final_links"))
    blocks.append('<p class="note">最终回答中实际出现的官方链接（不代表逐句证据支持）</p>' + ("".join(f'<p>{link(url, official=True)}</p>' for url in links) if links else '<p class="muted">未出现</p>'))
    if not turn.get("rag"):
        blocks.insert(0, '<p class="muted">本轮没有已记录的 RAG 调用，或 Evidence / Trace 不可用。不会重新检索以补齐。</p>')
    return "".join(blocks)


def section_composer(turn):
    data = mapping(turn.get("composer"))
    if not data:
        return ""
    body = pairs({"捕获的输入 Agent": data.get("input_agents")})
    for candidate in items(data.get("candidates")):
        confirmed = candidate.get("received_by_composer")
        body += collapsible(f"{candidate.get('agent_type')} · 独立回答 · Composer输入确认: {value_text(confirmed)}", markdown(candidate.get("answer")))
    for event in items(data.get("events")):
        body += pairs({k: v for k, v in event.items() if k != "answer"})
        if event.get("answer"):
            body += collapsible("实际 Composer 输出", markdown(event["answer"]))
    if data.get("calls"):
        body += model_table(data["calls"])
    body += collapsible("最终 HTTP 回答", markdown(turn.get("answer")))
    return collapsible("8 · 多 Agent 协作 / Composer", body)


def section_performance(turn):
    performance = mapping(turn.get("performance"))
    return pairs({"HTTP 状态码": turn.get("http_status"), "HTTP 客户端 ms": turn.get("http_ms"), "服务端 ms": turn.get("server_ms"), "后端 retryable": turn.get("retryable"), "业务错误代码": turn.get("error_code"), "逻辑模型调用": performance.get("count"), **mapping(performance.get("tokens")), **mapping(turn.get("counts"))}) + f'<p class="note">供应商 usage 字段覆盖：{h(coverage_text(performance))}。缓存读取与输入字段分别统计；并行模型耗时不可累加为墙钟时间。</p>' + pairs(mapping(performance.get("stages_ms"))) + pairs(mapping(turn.get("deadline"))) + model_table(items(performance.get("calls")))


def detail_panel(turn):
    i = turn["ordinal"]
    memory_ms = mapping(mapping(turn.get("performance")).get("stages_ms")).get("memory_read")
    memory = pairs({"轮次": i, "会话": turn.get("session_alias"), "沿用本次会话": turn.get("same_session"), "记忆读取耗时 ms": memory_ms,
                    "记忆读取状态": "完成该阶段（已返回回答）" if memory_ms is not None and turn.get("status") in ("success", "partial") else None,
                    "实际历史消息数量": None, "历史摘要": None, "情景记忆": None, "用户画像": None, "后端任务状态": None})
    memory += '<p class="note">未捕获的记忆字段保持不可观测。新 conv_id 不会清除同 user_id 的跨会话情景及画像。</p>'
    intent = pairs(mapping(turn.get("intent")))
    if turn.get("comparison"):
        intent += '<h4>客户端计算的相邻轮字段差异</h4>' + pairs(turn["comparison"]) + '<p class="note">仅比较同会话已记录的分类字段，非后端任务状态快照。</p>'
    skills = table(("Agent", "模型轮次", "实际注入名称", "截断", "状态"), [[s.get(k) for k in ("agent_type", "model_round", "name", "truncated", "status")] for s in items(turn.get("skills"))])
    return f'<div class="turn-detail" id="detail-{i}" {"" if i == 1 else "hidden"}><div class="detail-title"><span>第 {i:02d} 轮</span>{status_badge(turn.get("status"))}</div><p class="note">Trace：{shown(turn.get("trace_status"))}<br>Evidence：{shown(turn.get("evidence_status"))}</p>' + collapsible("1 · 会话与记忆", memory) + collapsible("2 · 意图识别", intent, opened=True) + collapsible("3 · Agent 路由", pairs(mapping(turn.get("agent")))) + collapsible("4 · Skills 注入（仅名称）", skills) + collapsible("5 · Agent Loop", section_loop(turn), opened=True) + collapsible("6 · 工具调用", section_tools(turn)) + collapsible("7 · RAG 检索", section_rag(turn)) + section_composer(turn) + collapsible("9 · 性能与 Token 统计", section_performance(turn)) + '</div>'


def conversation_card(turn):
    i = turn["ordinal"]
    agent = mapping(turn.get("agent"))
    role = agent.get("primary_agent") or agent.get("agent_type") or "未知"
    support = items(agent.get("supporting_agents"))
    source_count = sum(len(items(r.get("documents"))) for r in items(turn.get("rag")))
    chips = f'<span class="chip primary">{shown(role)}</span>' + "".join(f'<span class="chip">辅 · {shown(a)}</span>' for a in support)
    error = f'<p class="error-note">{shown(turn["error"])}</p>' if turn.get("error") else ""
    return f'<article class="round-card" id="round-{i}"><div class="round-head"><span>ROUND {i:02d} · {shown(turn.get("case_label") or turn.get("session_alias"))}</span>{status_badge(turn.get("status"))}</div><div class="message user"><div class="avatar">U</div><div><span class="message-label">用户</span><p class="question">{h(turn.get("question") or "")}</p></div></div><div class="message answer"><div class="avatar ai">M</div><div class="answer-body"><span class="message-label">最终 Agent 回答</span>{error}<div class="markdown">{markdown(turn.get("answer"))}</div><div class="turn-footer">{chips}<span class="chip">工具记录 {shown(mapping(turn.get("counts")).get("tool_records"))}</span><span class="chip">检索片段 {source_count if source_count else "未记录"}</span><span class="chip">{shown(turn.get("http_ms"))} ms HTTP</span><button type="button" class="select-detail" data-round="{i}">查看执行详情 →</button></div></div></div></article>'


def chart(rows):
    metrics = (("输入 Token", lambda r: mapping(mapping(r.get("performance")).get("tokens")).get("input_tokens"), "input"),
               ("输出 Token", lambda r: mapping(mapping(r.get("performance")).get("tokens")).get("output_tokens"), "output"),
               ("缓存读取 Token", lambda r: mapping(mapping(r.get("performance")).get("tokens")).get("cache_read_input_tokens"), "cache"),
               ("HTTP 耗时 ms", lambda r: r.get("http_ms"), "latency"))
    panels = []
    for title, getter, css in metrics:
        numbers = [number(getter(r)) for r in rows]
        peak = max([v for v in numbers if v is not None] or [1]) or 1
        bars = "".join(f'<div class="bar-row"><span>{r["ordinal"]:02d}</span><div class="bar-track"><i class="bar {css}" style="width:{min(100, v / peak * 100):.2f}%"></i></div><b>{shown(v)}</b></div>' if v is not None else f'<div class="bar-row"><span>{r["ordinal"]:02d}</span><span class="muted">未记录</span></div>' for r, v in zip(rows, numbers))
        panels.append(f'<div class="chart-panel"><h3>{h(title)}</h3>{bars}</div>')
    return '<div class="chart-grid">' + "".join(panels) + '</div>'


def report_html(meta, rows):
    stats = summarize(rows)
    historical = meta.get("kind") == "historical"
    mode = "历史资料 · 离线示例" if historical else "本次用户执行"
    session_status = {"completed": "已完成", "blocked": "健康检查未通过", "stopped": "已停止", "interrupted": "已中断", "running": "执行中"}.get(meta.get("status"), "未确认")
    metrics = (("计划 / 保存轮次", f"{meta.get('planned')} / {len(rows)}"), ("成功 / 部分 / 失败", f"{stats['success']} / {stats['partial']} / {stats['failed']}"),
               ("总实际耗时 ms", meta.get("elapsed_ms") if not historical else None), ("HTTP 累计 ms", stats["http_ms"]), ("服务端累计 ms", stats["server_ms"]),
               ("前台逻辑模型调用", stats["model_calls"]), ("工具请求", stats["tool_requests"]), ("工具实际执行", stats["tool_executions"]), ("复用", stats["duplicate_reuses"]), ("RAG 调用记录", stats["rag_calls"]),
               ("输入 Token", stats["input_tokens"]), ("输出 Token", stats["output_tokens"]), ("缓存读取 Token", stats["cache_read_input_tokens"]))
    cards = "".join(f'<div class="metric"><span>{h(name)}</span><strong>{shown(v)}</strong></div>' for name, v in metrics)
    nav = "".join(f'<button type="button" class="nav-turn{" active" if r["ordinal"] == 1 else ""}" data-round="{r["ordinal"]}"><span class="nav-number">ROUND {r["ordinal"]:02d}</span><strong>{h((r.get("question") or "")[:42])}</strong><span class="nav-meta">{shown(mapping(r.get("agent")).get("primary_agent"))} · {shown(r.get("http_ms"))} ms</span>{status_badge(r.get("status"))}</button>' for r in rows)
    summary_rows = []
    for r in rows:
        agent, intent, perf, counts = map(mapping, (r.get("agent"), r.get("intent"), r.get("performance"), r.get("counts")))
        tokens = mapping(perf.get("tokens"))
        summary_rows.append([r["ordinal"], intent.get("primary_intent"), agent.get("primary_agent"), agent.get("supporting_agents"), perf.get("count"), counts.get("tool_executions"), counts.get("rag_calls"), *[tokens.get(k) for k in TOKEN_FIELDS[:3]], r.get("http_ms"), STATUS.get(r.get("status"), "未确认")])
    health = mapping(meta.get("health"))
    notice = meta.get("note") or ("本次继续已有会话。" if meta.get("continued") else "本次使用新会话。") + "新会话 ID 隔离工作记忆及状态，同 user_id 仍可能共享画像/情景记忆。报告仅供个人学习。"
    incomplete = any(any(v != mapping(r.get("performance")).get("count") for v in mapping(mapping(r.get("performance")).get("coverage")).values()) or mapping(r.get("performance")).get("count") is None for r in rows)
    body = f'''<header class="top"><div><span class="eyebrow">MODELDESK / EXECUTION</span><h1>ModelDesk Agent Execution Report</h1><p>{h(mode)} · {shown(meta.get("created_at"))}</p></div><div class="top-status"><span class="health-dot {'ok' if health.get('ok') else ''}"></span> {"历史/运行时服务正常" if health.get('ok') else '服务状态未确认'}<span class="chip">RAG {shown(health.get('rag_mode'))}</span><span class="chip">{shown(health.get('chunk_count'))} chunks</span></div></header>
<main><section class="overview"><div class="overview-heading"><h2>会话概览</h2><span class="chip">{h(session_status)}</span></div><p class="notice">{h(notice)}</p><div class="metrics">{cards}</div><p class="muted">HTTP累计为请求客户端耗时之和，服务端累计为返回字段之和。总实际耗时包含观测和保存；历史示例没有新的运行耗时。Token各字段独立统计。{'Usage存在缺失，合计仅为已观测值。' if incomplete else '当前列表中的可用调用 usage 见各轮详情。'} 工具执行数采用 Agent Loop 控制计数，RAG 次数为记录到的工具调用；后台维护与SDK内部重试不计入前台逻辑次数。</p>{collapsible('服务检查记录', pairs(health))}</section>
<div class="workspace"><aside class="navigation"><div class="panel-heading"><h2>对话轮次</h2><span>{len(rows)}</span></div>{nav or '<p class="muted">无已发送轮次</p>'}</aside><section class="conversation"><div class="panel-heading"><h2>连续对话</h2><span>{'按历史场景顺序，跨会话已标注' if historical else '按真实发送顺序'}</span></div>{''.join(conversation_card(r) for r in rows) or '<div class="empty">未取得任何对话轮次，请查看服务检查。</div>'}</section><aside class="inspector"><div class="panel-heading"><h2>执行详情</h2><button type="button" id="wide-toggle" aria-expanded="false">展开</button></div>{''.join(detail_panel(r) for r in rows) or '<p class="muted">暂无详情</p>'}</aside></div>
<section class="summary"><h2>跨轮次统计</h2><p class="muted">仅展示已保存的实际数据。缺失值不视为零；不同会话标识见对话卡片。</p>{table(('轮次','主意图','主 Agent','辅助 Agent','模型调用','工具执行','RAG','输入 Token','输出 Token','缓存读取','HTTP ms','状态'), summary_rows)}{chart(rows) if rows else ''}</section></main><button id="back-top" class="back-top" type="button">↑ 返回顶部</button>'''
    return TEMPLATE.read_text(encoding="utf-8").replace("<!-- REPORT_CONTENT -->", body, 1)


def render_directory(directory):
    """No network, no model, no local_state access. Regenerate only report.html."""
    directory = Path(directory)
    meta = json.loads((directory / "session.json").read_text(encoding="utf-8-sig"))
    if meta.get("version") != "modeldesk-agent-demo-v1":
        raise ValueError("无法识别 agent_demo 实验目录")
    paths = sorted((p for p in (directory / "turns").glob("*.json") if p.stem.isdigit()), key=lambda p: int(p.stem))
    rows = [json.loads(path.read_text(encoding="utf-8-sig")) for path in paths]
    if any(type(r.get("ordinal")) is not int or r["ordinal"] <= 0 for r in rows) or len({r["ordinal"] for r in rows}) != len(rows):
        raise ValueError("轮次编号无效或重复")
    path = directory / "report.html"
    temporary = directory / "report.html.tmp"
    temporary.write_text(report_html(meta, rows), encoding="utf-8")
    temporary.replace(path)
    return path, rows
