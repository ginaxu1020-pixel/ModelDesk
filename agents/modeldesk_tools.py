"""只读 ModelDesk 演示工具。数据取自本地 JSON，不连接商业账户。"""
import json
from pathlib import Path

from agents.tools import make_tool

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "mock_business.json"


def _data():
    return json.loads(DATA_FILE.read_text(encoding="utf-8"))


def _account(req, args):
    data = _data()
    account_id = args.get("account_id") or "demo-account"
    account = data["accounts"].get(account_id)
    if account is None:
        return data, account_id, None
    return data, account_id, account


def get_api_error_details(req, args):
    code = str(args["error_code"]).strip()
    detail = _data()["errors"].get(code)
    return ({"success": False, "error": "模拟错误码目录未收录", "error_code": code} if detail is None else
            {**_demo(req,args),"success": True, "error_code": code, **detail,
             "official_reference":"https://openrouter.ai/docs/api_reference/errors-and-debugging"})


_ACCOUNT_PROPS = {"account_id": {"type": "string", "enum": ["demo-account"],
    "description": "仅支持只读模拟账户 demo-account；省略时使用该账户，与真实用户无关联"}}


def account_tools():
    return {
        name: make_tool(name, description, _ACCOUNT_PROPS, handler)
        for name, description, handler in (
            ("get_account_status", "读取本地模拟账户状态", get_account_status),
            ("get_usage_statistics", "读取本地模拟 Token 用量", get_usage_statistics),
            ("get_rate_limit", "读取演示限流观测状态，不查询真实限制", get_rate_limit),
            ("get_subscription_info", "兼容停用入口：不查询订阅", get_subscription_info),
        )
    }


def api_error_tools():
    return {"get_api_error_details": make_tool(
        "get_api_error_details", "从本地模拟错误码目录查询处理建议",
        {"error_code": {"type": "string"}}, get_api_error_details,
        required=["error_code"])}


# OpenRouter-facing demo contract. No commercial account endpoints are called.
def _demo(req,args):
    from datetime import datetime, timezone
    if args.get("account_id") not in (None, "demo-account"):
        raise ValueError("Only the simulated demo-account is supported")
    return {"is_simulated":True,"simulated":True,"source":"ModelDesk local demo fixture; not OpenRouter API",
            "as_of":datetime.now(timezone.utc).isoformat(),"account_id":"demo-account"}


def get_account_status(req,args):
    account=_data()['accounts']['demo-account']
    return {**_demo(req,args),"success":True,"status":account['status'],"balance":account['balance_usd'],"currency":"USD",
            "balance_scope":"simulated_account_credits",
            "key_budget":{"limit":10.0,"spent":2.0,"unit":"USD","scope":"simulated_key_spend_cap"},
            "note":"Demo snapshot only; does not diagnose the user's real account or 429 cause"}


def get_usage_statistics(req,args):
    account=_data()['accounts']['demo-account']
    return {**_demo(req,args),"success":True,"period":account['period'],"input_tokens":account['input_tokens'],
            "output_tokens":account['output_tokens'],"unit":"tokens","note":"Token usage is not a credit balance; demo values only"}


def get_rate_limit(req,args):
    return {**_demo(req,args),"success":True,"observed_limit":None,"unit":"requests/minute",
            "note":"No real rate-limit headers queried; consult official Limits and error metadata"}


def get_subscription_info(req,args):
    return {**_demo(req,args),"success":False,"error":"subscription_tool_disabled",
            "note":"No ModelDesk Free/Pro subscription exists; no real account subscription queried"}

