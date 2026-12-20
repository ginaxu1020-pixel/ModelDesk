"""The demo uses only the existing HTTP endpoints. POST is never retried."""

import json
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class HTTPClient:
    def __init__(self, base_url, timeout=75):
        parsed = urlsplit(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("BASE_URL 必须是不含凭据、查询参数的 HTTP(S) 地址")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def request(self, path, payload=None, timeout=None):
        body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = Request(self.base_url + path, data=body, headers={"Content-Type": "application/json; charset=utf-8"}, method="POST" if body is not None else "GET")
        started = time.monotonic()
        try:
            try:
                with self.opener.open(request, timeout=timeout or self.timeout) as response:
                    status = response.status
                    raw = response.read()
            except HTTPError as exc:
                status = exc.code
                with exc:
                    raw = exc.read()
            try:
                data = json.loads(raw.decode("utf-8-sig"))
            except (UnicodeError, ValueError):
                data = None
            return {"http_status": status, "data": data, "http_ms": round((time.monotonic() - started) * 1000, 1)}
        except (TimeoutError, URLError, OSError) as exc:
            timed_out = isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError)
            return {"http_status": None, "data": None, "http_ms": round((time.monotonic() - started) * 1000, 1),
                    "error": "网络超时，服务端结果未知" if timed_out else "网络连接异常，服务端结果未知", "timeout": timed_out}

    def health(self):
        return self.request("/health", timeout=8)

    def chat(self, payload):
        return self.request("/chat", payload)

    def trace(self, request_id, wait_seconds=3):
        """Read-only bounded polling. A mismatched ID is never accepted."""
        deadline = time.monotonic() + wait_seconds
        while True:
            result = self.request("/trace/tool/" + quote(request_id, safe=""), timeout=max(0.1, min(2, deadline - time.monotonic())))
            data = result.get("data")
            if result.get("http_status") == 200 and isinstance(data, dict):
                if data.get("request_id") != request_id:
                    return None, "Trace 请求标识不一致"
                if data.get("found"):
                    trace = data.get("trace")
                    if not isinstance(trace, dict) or trace.get("request_id") != request_id:
                        return None, "Trace 内容标识不一致"
                    return trace, "已关联"
            elif result.get("http_status") in (401, 403):
                return None, "Trace 需要管理权限"
            if time.monotonic() >= deadline:
                return None, "Trace 未找到或接口不可用"
            time.sleep(min(0.2, max(0, deadline - time.monotonic())))
