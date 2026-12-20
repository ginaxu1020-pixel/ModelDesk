"""用户手动执行 ModelDesk Agent 实验，或离线生成执行报告。"""

# =========================== 用户配置 ===========================
# 日常只修改这里的列表。一个问题为单轮，多个问题为同一会话的连续多轮。
# MESSAGES = [
#     "我的API调用失败了。",
#     "返回的是429。",
#     "但是我的账户还有余额，请查询演示账户余额。",
#     "那我现在应该怎么办？",
#     "先不管刚才的问题了，哪些模型支持图片输入？",
# ]

MESSAGES = [
    "Authorization Bearer请求头如何填写？API返回401怎么办？"
]

BASE_URL = "http://127.0.0.1:8010"  # 已启动的正式 ModelDesk 服务
USER_ID = "demo-account"  # 受控演示身份；服务端 Evidence 只采集该身份
CONV_ID = None  # None 创建新会话；填之前的 conv_id 继续会话（须同 user_id）
AUTO_OPEN_BROWSER = True  # 结束后打开本地报告
ENABLE_EVIDENCE = True  # 只读取既有记录，不改变服务端配置
STOP_ON_ERROR = True  # 失败时停止；partial 仍是已完成的部分回答
REQUEST_TIMEOUT = 75  # 秒；应大于服务端 Deadline
OUTPUT_DIR = "data/agent_demo"  # 相对 ModelDesk 根目录，或绝对路径
# ==============================================================

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import threading
import time
import uuid
import webbrowser

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from client import HTTPClient
from trace_parser import mapping, parse_turn, read_evidence, sanitize, subset
from report_builder import render_directory, summarize

RECORDS = ROOT / "data/eval/modeldesk/evidence_trace/records"
HISTORICAL = ROOT / "data/eval/modeldesk/e2e_final/http.json"
VERSION = "modeldesk-agent-demo-v1"


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    for attempt in range(4):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 3:
                raise
            time.sleep(0.02 * (attempt + 1))


def new_directory(base):
    base = Path(base).expanduser()
    if not base.is_absolute():
        base = ROOT / base
    directory = base / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
    (directory / "turns").mkdir(parents=True, exist_ok=False)
    return directory.resolve()


def health_summary(result):
    data = mapping(result.get("data"))
    startup = mapping(data.get("startup"))
    rag = mapping(data.get("rag"))
    preload = mapping(startup.get("rag_preload"))
    ok = result.get("http_status") == 200 and data.get("status") == "ok" and startup.get("ready") is not False
    return sanitize({"ok": ok, "http_status": result.get("http_status"), "status": data.get("status"),
                     "startup_ready": startup.get("ready"), "rag_ready": rag.get("ready"), "rag_mode": rag.get("mode"),
                     "chunk_count": rag.get("chunk_count"), "preload": subset(preload, ("enabled", "state", "elapsed_ms")),
                     "lifespan_ms": startup.get("lifespan_ms"), "error": result.get("error")})


def session_metadata(planned, mode, evidence_enabled, *, continued=False):
    return {"version": VERSION, "kind": mode, "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "planned": planned, "evidence_enabled": evidence_enabled, "continued": continued,
            "status": "running", "health": {}, "elapsed_ms": None}


def save_turn(directory, turn):
    write_json(directory / "turns" / f"{turn['ordinal']:02d}.json", turn)


def compare_intents(turn, previous):
    if previous is None or turn["session_alias"] != previous["session_alias"]:
        return
    first, second = mapping(previous.get("intent")), mapping(turn.get("intent"))
    if not first.get("primary_intent") or not second.get("primary_intent"):
        return
    first_agent, second_agent = mapping(previous.get("agent")), mapping(turn.get("agent"))
    changes = {"previous_primary": first.get("primary_intent"), "current_primary": second.get("primary_intent"),
               "previous_agent": first_agent.get("primary_agent"), "current_agent": second_agent.get("primary_agent"),
               "previous_supporting": first_agent.get("supporting_agents"), "current_supporting": second_agent.get("supporting_agents")}
    if first.get("structured_valid") is True and second.get("structured_valid") is True:
        old_active = set([first.get("primary_intent"), *first.get("secondary_intents", [])]) - {None}
        new_active = set([second.get("primary_intent"), *second.get("secondary_intents", [])]) - {None}
        changes.update(active_added=sorted(new_active - old_active), active_removed=sorted(old_active - new_active),
                       explicitly_negated=second.get("negated_intents", []))
    turn["comparison"] = changes


def validate_chat(data, expected_conv_id):
    if not isinstance(data, dict):
        return False, "未收到有效 JSON 对话响应"
    if not isinstance(data.get("conv_id"), str) or not data["conv_id"]:
        return False, "响应无有效 conv_id，会话状态不可确认"
    if expected_conv_id is not None and data["conv_id"] != expected_conv_id:
        return False, "后端返回的 conv_id 与预期不一致"
    if not isinstance(data.get("request_id"), str) or not data["request_id"]:
        return False, "响应无有效 request_id"
    if not isinstance(data.get("response"), str) or data.get("status") not in ("success", "partial", "failed"):
        return False, "响应缺失回答或合法业务状态"
    return True, None


def send_with_progress(client, payload, label):
    """Only the caller sends HTTP; a short-lived thread prints waiting progress."""
    finished = threading.Event()
    started = time.monotonic()

    def heartbeat():
        while not finished.wait(10):
            print(f"{label} 正在等待服务，已等待 {time.monotonic() - started:.0f}s...", flush=True)

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        return client.chat(payload)
    finally:
        finished.set()
        thread.join()


def run_session(directory, messages, user_id, conv_id, client, evidence_enabled=True, stop_on_error=True, evidence_dir=RECORDS):
    """Execute each input at most once; injectable client for offline tests."""
    messages = list(messages)
    meta = session_metadata(len(messages), "live", evidence_enabled, continued=conv_id is not None)
    # Full IDs are intentionally in a separate local-only file, never loaded by renderer.
    local = {"user_id": user_id, "conv_id": conv_id, "requests": []}
    write_json(directory / "session.json", meta)
    write_json(directory / "local_state.json", local)
    started = time.monotonic()
    rows = []
    try:
        print("正在检查 ModelDesk 服务 /health...", flush=True)
        meta["health"] = health_summary(client.health())
        write_json(directory / "session.json", meta)
        if not meta["health"]["ok"]:
            meta.update(status="blocked", note="健康检查失败，未发送任何问题。")
            return rows
        print(f"服务可用 | RAG: {meta['health'].get('rag_mode') or '未报告'} | ready: {meta['health'].get('rag_ready')}", flush=True)
        if meta["health"].get("rag_ready") is not True:
            print("RAG 尚未确认就绪；实际检索状态以每轮记录为准。", flush=True)
        for i, question in enumerate(messages, 1):
            label = f"[{i}/{len(messages)}]"
            client_id = str(uuid.uuid4())
            entry = {"ordinal": i, "client_request_id": client_id, "state": "sending", "conv_id": conv_id}
            local["requests"].append(entry)
            write_json(directory / "local_state.json", local)
            print(f"{label} 正在发送用户问题...", flush=True)
            try:
                response = send_with_progress(client, {"message": question, "user_id": user_id, "conv_id": conv_id, "client_request_id": client_id}, label)
            except KeyboardInterrupt:
                response = {"http_status": None, "data": None, "error": "用户中断等待，服务端结果未知"}
            data = response.get("data")
            known, validation_error = validate_chat(data, conv_id)
            code = response.get("http_status")
            ids = (user_id, conv_id, client_id, mapping(data).get("conv_id"), mapping(data).get("request_id"))
            if known and code is not None and (200 <= code < 300 or data.get("status") == "failed"):
                conv_id = data["conv_id"]
                local["conv_id"] = conv_id
                request_id = data["request_id"]
                entry.update(conv_id=conv_id, request_id=request_id, state="received")
                write_json(directory / "local_state.json", local)
                turn = parse_turn(data, None, None, question=question, ordinal=i, session_alias="会话 01", same_session=i > 1,
                                  identifiers=ids, http_status=code, http_ms=response.get("http_ms"),
                                  trace_status="等待读取", evidence_status="等待读取")
                compare_intents(turn, rows[-1] if rows else None)
                save_turn(directory, turn)  # Persist the paid answer before observation GETs.
                rows.append(turn)
                print(f"{label} Agent响应已保存，正在读取 Trace / Evidence...", flush=True)
                try:
                    trace, trace_status = client.trace(request_id)
                    if trace is not None and trace.get("request_id") != request_id:
                        trace, trace_status = None, "Trace 内容标识不一致"
                    record, evidence_status = read_evidence(evidence_dir, request_id, mapping(trace).get("evidence_observation"), enabled=evidence_enabled)
                    turn = parse_turn(data, trace, record, question=question, ordinal=i, session_alias="会话 01", same_session=i > 1,
                                      identifiers=ids, http_status=code, http_ms=response.get("http_ms"), trace_status=trace_status, evidence_status=evidence_status)
                    compare_intents(turn, rows[-2] if len(rows) > 1 else None)
                    save_turn(directory, turn)
                    rows[-1] = turn
                except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, KeyboardInterrupt) as exc:
                    # The already saved answer is still valid even if observation is malformed.
                    turn = rows[-1]
                    turn["trace_status"] = "观察阶段中断/解析失败，保留已接收回答"
                    turn["evidence_status"] = "观察未完成"
                    save_turn(directory, turn)
                    if isinstance(exc, KeyboardInterrupt):
                        meta.update(status="interrupted", note="用户中断读取观测信息，未发送后续问题。")
                        break
                entry["state"] = "observed"
                write_json(directory / "local_state.json", local)
                print(f"{label} {turn['status']} · {turn['agent'].get('primary_agent') or 'Agent 未报告'} · HTTP {(turn.get('http_ms') or 0) / 1000:.2f}s", flush=True)
                if turn["status"] == "failed" and (stop_on_error or data.get("error_code") == "tool_outcome_unknown"):
                    note = "工具副作用结果未知，已停止后续请求。" if data.get("error_code") == "tool_outcome_unknown" else "业务失败，已按 STOP_ON_ERROR 停止。"
                    meta.update(status="stopped", note=note)
                    break
            else:
                # On uncertain transport/invalid receipt, always stop. Do not infer a
                # new conversation or issue the same paid POST (including redirects).
                reason = response.get("error") or (f"HTTP {code}，未确认业务响应" if code is not None and not 200 <= code < 300 else validation_error)
                status = "timeout" if response.get("timeout") or code == 504 else "failed"
                turn = parse_turn({}, None, None, question=question, ordinal=i, session_alias="会话 01", same_session=i > 1,
                                  identifiers=ids, http_status=code, http_ms=response.get("http_ms"), status=status,
                                  error=reason or "未确认服务端结果", trace_status="无法安全关联", evidence_status="无法安全关联")
                save_turn(directory, turn)
                rows.append(turn)
                entry["state"] = "unknown_or_error"
                write_json(directory / "local_state.json", local)
                if not stop_on_error and conv_id is not None and code == 422:
                    # FastAPI request validation occurs before the chat handler.
                    print(f"{label} 请求校验失败，保留现有会话并继续下一条新问题。", flush=True)
                    continue
                meta.update(status="stopped", note="响应或会话状态未确认，为防止重复付费及错误续话已停止；不会自动重发。")
                print(f"{label} {status}，已保存失败轮次并停止。", flush=True)
                break
        if meta["status"] == "running":
            meta["status"] = "completed"
        return rows
    finally:
        meta["elapsed_ms"] = round((time.monotonic() - started) * 1000, 1)
        if meta["status"] == "running":
            meta.update(status="interrupted", note="执行中断，保留已保存记录。")
        write_json(directory / "session.json", meta)
        render_directory(directory)


def historical_example(directory, source=HISTORICAL, evidence_dir=RECORDS):
    """Use the existing 15 scenarios/17 turns, not a newly run session."""
    if not source.is_file():
        raise FileNotFoundError("历史示例需要自行提供原始授权HTTP记录及Evidence；发布版不包含历史结果。")
    data = json.loads(source.read_text(encoding="utf-8-sig"))
    rows = data["rows"]
    meta = session_metadata(len(rows), "historical", True)
    meta.update(status="completed", note="历史离线测试：原 15 场景 / 17 轮，包含独立会话；未发送新请求。")
    meta["health"] = health_summary({"http_status": 200, "data": data.get("health_before")})
    aliases, previous, report_rows = {}, {}, []
    for i, row in enumerate(rows, 1):
        conv = row["conv_id"]
        alias = aliases.setdefault(conv, f"历史会话 {len(aliases) + 1:02d}")
        trace = row.get("trace")
        if not isinstance(trace, dict) or trace.get("request_id") != row.get("request_id"):
            trace = None
        info = mapping(row.get("evidence"))
        record, evidence_status = read_evidence(evidence_dir, row.get("request_id"), info, info.get("sha256"), wait_seconds=0)
        turn = parse_turn(row, trace, record, question=row.get("query", ""), ordinal=i, label=f"{row['case_id']} / 第 {row['turn'] + 1} 轮",
                          session_alias=alias, same_session=conv in previous, identifiers=("demo-account", conv, row.get("client_request_id"), row.get("request_id")),
                          http_status=row.get("http_status", 200 if row.get("http_success") else None), http_ms=row.get("http_ms"),
                          trace_status="历史 HTTP Trace 已关联" if trace else "历史 Trace 不可用", evidence_status=evidence_status)
        compare_intents(turn, previous.get(conv))
        previous[conv] = turn
        save_turn(directory, turn)
        report_rows.append(turn)
    write_json(directory / "session.json", meta)
    report, _ = render_directory(directory)
    return report, report_rows


def print_summary(directory, rows, *, display_conv=False):
    stats = summarize(rows)
    print(f"\n已保存 {len(rows)} 轮 | 成功 {stats['success']} | 部分完成 {stats['partial']} | 失败/超时 {stats['failed']}")
    print(f"逻辑模型调用 {stats['model_calls']} | 工具实际执行 {stats['tool_executions']} | 输入Token {stats['input_tokens']} | 输出Token {stats['output_tokens']}")
    print(f"HTTP累计耗时 {stats['http_ms']} ms | 服务端累计耗时 {stats['server_ms']} ms（均为已观测值）")
    meta = json.loads((directory / "session.json").read_text(encoding="utf-8"))
    if meta.get("elapsed_ms") is not None:
        print(f"实验实际总耗时 {meta['elapsed_ms'] / 1000:.2f}s（含观察与保存）")
    print(f"HTML报告: {directory / 'report.html'}")
    if display_conv:
        state = json.loads((directory / "local_state.json").read_text(encoding="utf-8"))
        print(f"后续续话 CONV_ID: {state.get('conv_id') or '未确认'}（须保持同一 USER_ID）")
    if meta.get("note"):
        print(meta["note"])


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--render-only", type=Path, metavar="实验目录")
    mode.add_argument("--historical-example", action="store_true", help="读取已保存真实验收数据生成离线示例，不联网")
    parser.add_argument("--no-open", action="store_true", help="不自动打开浏览器")
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--conv-id", default=CONV_ID)
    parser.add_argument("--user-id", default=USER_ID)
    parser.add_argument("--no-evidence", action="store_true")
    args = parser.parse_args()
    if args.render_only:
        directory = args.render_only.expanduser().resolve()
        report, rows = render_directory(directory)
        print_summary(directory, rows)
    elif args.historical_example:
        directory = new_directory(OUTPUT_DIR)
        report, rows = historical_example(directory)
        print_summary(directory, rows)
    else:
        messages = [MESSAGES] if isinstance(MESSAGES, str) else MESSAGES
        if not isinstance(messages, (list, tuple)) or not messages or any(not isinstance(m, str) or not m.strip() or len(m) > 12000 for m in messages):
            parser.error("MESSAGES 必须包含一个或多个非空字符串，每条不超过12000字符")
        if REQUEST_TIMEOUT <= 50:
            parser.error("REQUEST_TIMEOUT 必须大于默认服务端50秒 Deadline")
        if not args.user_id.strip() or (args.conv_id is not None and not args.conv_id.strip()):
            parser.error("USER_ID 或指定的 CONV_ID 不能是空字符串")
        client = HTTPClient(args.base_url, REQUEST_TIMEOUT)
        directory = new_directory(OUTPUT_DIR)
        rows = run_session(directory, messages, args.user_id, args.conv_id, client, ENABLE_EVIDENCE and not args.no_evidence, STOP_ON_ERROR)
        report = directory / "report.html"
        print_summary(directory, rows, display_conv=True)
    if AUTO_OPEN_BROWSER and not args.no_open:
        try:
            if not webbrowser.open(report.resolve().as_uri()):
                print("未能自动打开浏览器，请手动打开上述 HTML。")
        except (OSError, webbrowser.Error):
            print("未能自动打开浏览器，请手动打开上述 HTML。")


if __name__ == "__main__":
    main()
