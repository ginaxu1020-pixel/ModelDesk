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
    "我使用Windows系统，想通过Python SDK接入OpenRouter。",
    "请记住，以后优先给我Python代码示例，回答尽量简洁。",
    "我的API调用失败了。",
    "返回的是401。",
    "现在认证问题解决了，但是出现了429。",
    "同时帮我查询一下模拟账户的Credits余额。",
    "不用查余额了，继续解决429问题。",
    "换个问题，哪些模型支持图片输入？",
    "我之前遇到过哪些API错误？",
    "我使用的是什么操作系统？有什么回答偏好？",
]

BASE_URL = "http://127.0.0.1:8010"  # 已启动的正式 ModelDesk 服务
USER_ID = "demo-account"  # 受控演示身份；服务端 Evidence 只采集该身份
CONV_ID = None  # None 创建新会话；填之前的 conv_id 继续会话（须同 user_id）
AUTO_OPEN_BROWSER = True  # 结束后打开本地报告
ENABLE_EVIDENCE = True  # 只读取既有记录，不改变服务端配置
ENABLE_MEMORY_DETAILS = True
WAIT_FOR_MEMORY_UPDATE = True
MEMORY_WAIT_TIMEOUT = 45
RECALL_MESSAGES = [
    "我的测试项目代号是 Atlas-74，接下来我们讨论几个其他问题。",
    "OpenRouter是什么？请简要回答。",
    "什么是API Key？请简要回答。",
    "什么是Token？请简要回答。",
    "什么是流式输出？请简要回答。",
    "我在这次对话最初提过的测试项目代号是什么？",
]
STOP_ON_ERROR = True  # 失败时停止；partial 仍是已完成的部分回答
REQUEST_TIMEOUT = 75  # 秒；应大于服务端 Deadline
OUTPUT_DIR = "data/agent_demo"  # 相对 ModelDesk 根目录，或绝对路径
# ==============================================================

import argparse
import hashlib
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
from memory_details import read_memory, record_ref, refresh_session

RECORDS = ROOT / "data/eval/modeldesk/evidence_trace/records"
MEMORY_RECORDS = ROOT / "data/agent_demo/memory_trace"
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
                     "lifespan_ms": startup.get("lifespan_ms"), "error": result.get("error"),
                     "memory": subset(mapping(data.get("memory")), ("version", "isolated_demo_supported",
                         "memory_trace_enabled", "evidence_trace_enabled", "intent_strategy", "read_memory_available",
                         "intent_protocol_version", "archive_protocol_version"))})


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
        old_active = set(first.get('effective_active_intents') if first.get('effective_active_intents') is not None else [first.get("primary_intent"), *first.get("secondary_intents", [])]) - {None, 'other'}
        new_active = set(second.get('effective_active_intents') if second.get('effective_active_intents') is not None else [second.get("primary_intent"), *second.get("secondary_intents", [])]) - {None, 'other'}
        changes.update(active_added=sorted(new_active - old_active), active_removed=sorted(old_active - new_active))
        if 'negated_intents' in second:  # Previously saved reports remain readable.
            changes['explicitly_negated'] = second['negated_intents']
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


def run_session(directory, messages, user_id, conv_id, client, evidence_enabled=True, stop_on_error=True, evidence_dir=RECORDS,
                *, memory_enabled=ENABLE_MEMORY_DETAILS, wait_memory=WAIT_FOR_MEMORY_UPDATE,
                memory_wait_timeout=MEMORY_WAIT_TIMEOUT, memory_dir=MEMORY_RECORDS, demo_namespace=None,
                resume=False, max_turns=None, require_s2=False):
    """Execute each input at most once; injectable client for offline tests."""
    messages = list(messages)
    messages_hash = hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest()
    runtime_hash = None
    if require_s2:
        from core.release_identity import runtime_identity
        from core.structured_intent import VERSION as protocol_version
        runtime_hash = runtime_identity()['runtime_sha256']
    rows = []
    if resume:
        local=json.loads((directory/'local_state.json').read_text(encoding='utf-8'))
        meta=json.loads((directory/'session.json').read_text(encoding='utf-8'))
        if (local.get('messages_sha256') != messages_hash or local.get('user_id') != user_id
                or local.get('base_url') != getattr(client,'base_url',None) or local.get('runtime_sha256') != runtime_hash):
            raise ValueError('Resume input, service or release differs')
        demo_namespace=local.get('demo_memory_namespace');conv_id=local.get('conv_id')
        for entry in local['requests']:
            path=directory/'turns'/f"{entry['ordinal']:02d}.json"
            if entry['ordinal']!=len(rows)+1 or entry.get('state')!='observed' or not path.is_file():
                raise ValueError('A previous request is indeterminate or observation is incomplete; inspect its journal before resuming')
            turn=json.loads(path.read_text(encoding='utf-8'))
            if turn.get('status') not in ('success','partial'):
                raise ValueError('Previous request did not complete successfully; refusing to repeat any paid POST')
            rows.append(turn)
        meta.update(status='running', note='从已完整保存轮次继续')
    else:
        if (directory/'session.json').exists():
            raise ValueError('Session already exists; use --resume')
        meta = session_metadata(len(messages), "live", evidence_enabled, continued=conv_id is not None)
        # Full IDs are intentionally in a separate local-only file, never loaded by renderer.
        local = {"user_id": user_id, "conv_id": conv_id, "requests": [], 'messages_sha256':messages_hash,
                 'base_url':getattr(client,'base_url',None),'runtime_sha256':runtime_hash}
        if demo_namespace:
            local["demo_memory_namespace"] = demo_namespace
            meta["memory_architecture"] = "v2"
            meta["isolated_memory"] = True
        if require_s2:
            meta['required_protocol']=protocol_version
    write_json(directory / "session.json", meta)
    write_json(directory / "local_state.json", local)
    started = time.monotonic()
    try:
        print("正在检查 ModelDesk 服务 /health...", flush=True)
        health=client.health()
        meta["health"] = health_summary(health)
        write_json(directory / "session.json", meta)
        if not meta["health"]["ok"]:
            meta.update(status="blocked", note="健康检查失败，未发送任何问题。")
            return rows
        if demo_namespace:
            capability = mapping(meta["health"].get("memory"))
            if capability.get("version") != 2 or capability.get("isolated_demo_supported") is not True:
                meta.update(status="blocked", note="服务尚未确认支持 V2 隔离记忆，未发送任何问题。")
                return rows
            if (capability.get("intent_strategy") != "structured" or capability.get("read_memory_available") is not True
                    or (evidence_enabled and capability.get("evidence_trace_enabled") is not True)
                    or (evidence_enabled and memory_enabled and capability.get("memory_trace_enabled") is not True)):
                meta.update(status="blocked", note="V2 服务的结构化意图、历史回读或观测配置未就绪，未发送任何问题。")
                return rows
        if require_s2:
            capability=mapping(mapping(health.get('data')).get('memory'))
            if capability.get('intent_protocol_version')!=protocol_version or capability.get('runtime_sha256')!=runtime_hash:
                meta.update(status='blocked',note='服务版本或源码Hash与本地S2不一致，未发送新问题。')
                return rows
        print(f"服务可用 | RAG: {meta['health'].get('rag_mode') or '未报告'} | ready: {meta['health'].get('rag_ready')}", flush=True)
        if meta["health"].get("rag_ready") is not True:
            print("RAG 尚未确认就绪；实际检索状态以每轮记录为准。", flush=True)
        for i, question in enumerate(messages, 1):
            if i <= len(rows):
                continue
            if max_turns is not None and i > max_turns:
                meta.update(status='paused',note='达到本次计划上限，可继续同一实验目录。')
                break
            label = f"[{i}/{len(messages)}]"
            client_id = str(uuid.uuid4())
            entry = {"ordinal": i, "client_request_id": client_id, "state": "sending", "conv_id": conv_id}
            local["requests"].append(entry)
            write_json(directory / "local_state.json", local)
            print(f"{label} 正在发送用户问题...", flush=True)
            try:
                payload = {"message": question, "user_id": user_id, "conv_id": conv_id, "client_request_id": client_id}
                if demo_namespace:
                    payload["demo_memory_namespace"] = demo_namespace
                response = send_with_progress(client, payload, label)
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
                if evidence_enabled and memory_enabled:
                    turn['memory_record_ref'] = record_ref(request_id)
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
                    if evidence_enabled and memory_enabled:
                        turn['memory_record_ref'] = record_ref(request_id)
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
                if evidence_enabled and memory_enabled:
                    turn['memory_record_ref'] = record_ref(request_id)
                    try:
                        turn['memory_details'] = read_memory(memory_dir, request_id, client_id, ids,
                            memory_wait_timeout if wait_memory else 0)
                    except (OSError, ValueError, TypeError, AttributeError):
                        turn['memory_details'] = {'status': 'unrecorded', 'background_status': 'unrecorded'}
                    save_turn(directory, turn)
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
    mode.add_argument("--refresh-memory", type=Path, metavar="实验目录", help="按私有请求映射重新读取本地记忆观测，离线刷新 HTML")
    parser.add_argument("--no-open", action="store_true", help="不自动打开浏览器")
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--conv-id", default=CONV_ID)
    parser.add_argument("--user-id", default=USER_ID)
    parser.add_argument("--no-evidence", action="store_true")
    parser.add_argument("--no-memory-details", action="store_true")
    parser.add_argument("--wait-memory", action="store_true", help="客户端限时等待对应后台任务")
    parser.add_argument("--memory-v2", action="store_true", help="使用隔离记忆命名空间运行 Memory V2 多轮演示")
    parser.add_argument("--recall-scenario", action="store_true", help="使用可选的主动历史回读测试场景")
    parser.add_argument('--run-dir',type=Path,help='单独实验目录（新建，或配合--resume继续）')
    parser.add_argument('--resume',action='store_true',help='仅继续已完整保存的轮次，不重发旧请求')
    parser.add_argument('--max-turns',type=int,help='本次执行至指定总轮数；续跑时去掉上限')
    parser.add_argument('--require-s2',action='store_true',help='验证服务加载本地最终S2源码Hash')
    args = parser.parse_args()
    if args.render_only:
        directory = args.render_only.expanduser().resolve()
        report, rows = render_directory(directory)
        print_summary(directory, rows)
    elif args.refresh_memory:
        directory = args.refresh_memory.expanduser().resolve()
        refresh_session(directory, MEMORY_RECORDS, write_json,
                        wait_seconds=MEMORY_WAIT_TIMEOUT if args.wait_memory else 0)
        report, rows = render_directory(directory)
        print_summary(directory, rows)
    else:
        messages = RECALL_MESSAGES if args.recall_scenario else ([MESSAGES] if isinstance(MESSAGES, str) else MESSAGES)
        isolated = args.memory_v2 or args.recall_scenario or (args.user_id == "demo-account" and args.conv_id is None)
        if isolated and (args.user_id != "demo-account" or args.conv_id):
            parser.error("隔离实验只支持 demo-account 新会话")
        if not isinstance(messages, (list, tuple)) or not messages or any(not isinstance(m, str) or not m.strip() or len(m) > 12000 for m in messages):
            parser.error("MESSAGES 必须包含一个或多个非空字符串，每条不超过12000字符")
        if REQUEST_TIMEOUT <= 50:
            parser.error("REQUEST_TIMEOUT 必须大于默认服务端50秒 Deadline")
        if not args.user_id.strip() or (args.conv_id is not None and not args.conv_id.strip()):
            parser.error("USER_ID 或指定的 CONV_ID 不能是空字符串")
        client = HTTPClient(args.base_url, REQUEST_TIMEOUT)
        if args.resume and args.run_dir is None:
            parser.error('--resume requires --run-dir')
        if args.max_turns is not None and args.max_turns<1:
            parser.error('--max-turns must be positive')
        if args.run_dir is None:
            directory = new_directory(OUTPUT_DIR)
        else:
            directory=args.run_dir.expanduser().resolve()
            if not args.resume:
                (directory/'turns').mkdir(parents=True,exist_ok=False)
        rows = run_session(directory, messages, args.user_id, args.conv_id, client, ENABLE_EVIDENCE and not args.no_evidence, STOP_ON_ERROR,
                           memory_enabled=ENABLE_MEMORY_DETAILS and not args.no_memory_details,
                           wait_memory=WAIT_FOR_MEMORY_UPDATE or args.wait_memory,
                           demo_namespace=uuid.uuid4().hex if isolated else None,
                           resume=args.resume,max_turns=args.max_turns,require_s2=args.require_s2)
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
