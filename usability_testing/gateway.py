"""Forward one trial's model requests without giving the guest an OpenRouter key."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import secrets
import threading
from typing import Iterator
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


@dataclass
class RequestUsage:
    """Keep the latest cumulative usage report for one model request."""

    total_tokens: int | None = None
    cost: Decimal | None = None

    def observe(self, payload: bytes) -> None:
        if b'"usage"' not in payload:
            return
        try:
            data = json.loads(payload, parse_float=Decimal)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return
        usage = data.get("usage") if isinstance(data, dict) else None
        if not isinstance(usage, dict):
            return
        if isinstance(usage.get("total_tokens"), int):
            self.total_tokens = usage["total_tokens"]
        cost = usage.get("cost")
        if isinstance(cost, Decimal) or type(cost) is int:
            self.cost = Decimal(cost)


@contextmanager
def gateway(model: str, key: str, requests: list[RequestUsage]) -> Iterator[tuple[int, str]]:
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            # The selected model is configured explicitly for this trial.
            if self.path.partition("?")[0] != "/api/v1/models/user":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"data":[]}')

        def do_POST(self) -> None:
            if self.path != "/api/v1/chat/completions" or self.headers.get("Authorization") != f"Bearer {token}":
                self.send_error(403)
                return
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 16 * 1024 * 1024:
                self.send_error(413)
                return
            data = json.loads(self.rfile.read(length))
            if data.get("model") != model or "models" in data:
                self.send_error(400, "Unexpected model")
                return
            request = Request(
                "https://openrouter.ai/api/v1/chat/completions", json.dumps(data).encode(),
                {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            )
            usage = RequestUsage()
            requests.append(usage)
            try:
                response = urlopen(request, timeout=180)
            except HTTPError as exc:
                response = exc
            except URLError:
                self.send_error(502)
                return
            with response:
                self.send_response(response.status)
                self.send_header("Content-Type", response.headers["Content-Type"])
                self.end_headers()
                if response.headers["Content-Type"].startswith("text/event-stream"):
                    event_data: list[bytes] = []
                    for line in response:
                        self.wfile.write(line)
                        if line.startswith(b"data:"):
                            event_data.append(line[5:].removeprefix(b" ").rstrip(b"\r\n"))
                        elif line in (b"\n", b"\r\n") and event_data:
                            usage.observe(b"\n".join(event_data))
                            event_data.clear()
                else:
                    body = response.read()
                    usage.observe(body)
                    self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port, token
        finally:
            server.shutdown()
            thread.join()
