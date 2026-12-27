"""Serve the public calculator and compute every result with coldhollow.proforma.

Open http://127.0.0.1:8765 after:

    python scripts/serve_calculator.py
"""
from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from coldhollow.calculator import EXAMPLE_TOWN, compute_request, load_calculator_towns

WEB = ROOT / "web" / "calculator"
HOST = "127.0.0.1"
PORT = 8765


def towns_payload() -> list[dict[str, Any]]:
    return [EXAMPLE_TOWN, *load_calculator_towns()]


class CalculatorHandler(BaseHTTPRequestHandler):
    page_html: str | None = None

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            html = self.page_html
            if html is None:
                html = (WEB / "index.html").read_text(encoding="utf-8")
            self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/towns.json":
            body = json.dumps(towns_payload()).encode("utf-8")
            self._send(200, body, "application/json")
            return
        self.send_error(404)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path != "/api/compute":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            result = compute_request(payload)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            body = json.dumps({"error": str(exc)}).encode("utf-8")
            self._send(400, body, "application/json")
            return
        self._send(200, json.dumps(result).encode("utf-8"), "application/json")


def serve(port: int = PORT, page_html: str | None = None) -> None:
    handler = type(
        "BoundCalculatorHandler",
        (CalculatorHandler,),
        {"page_html": page_html},
    )
    print(f"Calculator: http://{HOST}:{port} (Ctrl+C to stop)")
    ThreadingHTTPServer((HOST, port), handler).serve_forever()


if __name__ == "__main__":
    serve()
