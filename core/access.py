"""可选 Bearer 身份映射。生产模式必须配置，开发模式限本机部署。"""
import hashlib
import hmac
import json
import os
import re


def isolated_demo_user(namespace):
    if not re.fullmatch(r"[a-f0-9]{32}", namespace):
        raise ValueError("invalid_demo_namespace")
    return "demo-account:memory-v2:" + namespace


def is_isolated_demo_user(user_id):
    return isinstance(user_id, str) and bool(re.fullmatch(r"demo-account:memory-v2:[a-f0-9]{32}", user_id))


def trace_demo_user(user_id):
    return user_id == "demo-account" or is_isolated_demo_user(user_id)


def identity(authorization):
    raw = os.getenv('MODELDESK_API_TOKENS', '').strip()
    if not raw:
        if os.getenv('MODELDESK_ENV', 'development') == 'production':
            raise ValueError('production 模式必须设置 MODELDESK_API_TOKENS')
        return None
    entries = json.loads(raw)
    if not isinstance(entries, dict) or not entries:
        raise ValueError('MODELDESK_API_TOKENS 必须为非空对象')
    for token, account in entries.items():
        if len(token) < 24 or not isinstance(account, dict) or not isinstance(account.get('user_id'), str) or not account.get('user_id') or account.get('role') not in ('user', 'admin'):
            raise ValueError('API Token 配置无效')
    supplied = authorization[7:] if authorization.startswith('Bearer ') else ''
    digest = hashlib.sha256(supplied.encode()).digest()
    for token, account in entries.items():
        if hmac.compare_digest(hashlib.sha256(token.encode()).digest(), digest):
            return account
    return {}
