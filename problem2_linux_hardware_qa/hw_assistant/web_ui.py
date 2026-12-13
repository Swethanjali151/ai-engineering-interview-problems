"""Lightweight local web chat UI for Problem 2 (Linux Hardware Q&A Assistant)."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .planner import HardwareAssistant


WEB_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Linux Hardware Q&amp;A Assistant</title>
<style>
  :root { --bg: #0f172a; --card: #1e293b; --muted: #94a3b8; --text: #f1f5f9; --accent: #38bdf8; --ok: #34d399; }
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); }
  header { padding: 16px 26px; border-bottom: 1px solid #334155; display: flex; justify-content: space-between; align-items: center; }
  h1 { margin: 0; font-size: 1.15rem; }
  .muted { color: var(--muted); font-size: 0.88rem; }
  main { max-width: 960px; margin: 22px auto; padding: 0 18px; }
  .card { background: var(--card); border: 1px solid #334155; border-radius: 10px; padding: 16px; margin-bottom: 16px; }
  .chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
  .chip { background: #0f172a; border: 1px solid #334155; color: var(--accent); padding: 6px 10px; border-radius: 999px; cursor: pointer; font-size: 0.85rem; }
  .msg { padding: 12px 14px; border-radius: 8px; margin-bottom: 10px; background: #0f172a; }
  .msg.user { border-left: 3px solid var(--accent); }
  .msg.bot { border-left: 3px solid var(--ok); }
  .tools { margin-top: 6px; font-size: 0.8rem; color: var(--muted); }
  form { display: flex; gap: 10px; }
  input { flex: 1; background: #0f172a; color: var(--text); border: 1px solid #334155; border-radius: 6px; padding: 10px 12px; font-size: 0.95rem; }
  button { background: var(--accent); color: #0f172a; border: none; padding: 10px 16px; border-radius: 6px; font-weight: 600; cursor: pointer; }
  pre { background: #020617; padding: 10px; border-radius: 6px; overflow-x: auto; font-size: 0.8rem; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Linux Hardware Q&amp;A Assistant</h1>
    <div class="muted" id="modeBadge">Read-only allow-listed tool-calling · Local-first</div>
  </div>
  <button onclick="clearChat()">Clear</button>
</header>
<main>
  <div class="card">
    <form onsubmit="sendQ(event)">
      <input id="qInput" placeholder="Ask about your hardware (e.g., Can I add more RAM, and how much?)" />
      <button type="submit">Ask</button>
    </form>
    <div class="chips">
      <button type="button" class="chip" onclick="quick('How much RAM do I have?')">How much RAM do I have?</button>
      <button type="button" class="chip" onclick="quick('Is my SSD NVMe?')">Is my SSD NVMe?</button>
      <button type="button" class="chip" onclick="quick('Can I add more RAM, and how much?')">Can I add more RAM, and how much?</button>
      <button type="button" class="chip" onclick="quick('and what about the GPU?')">and what about the GPU?</button>
      <button type="button" class="chip" onclick="quick('Give me a full hardware summary')">Full hardware summary</button>
    </div>
  </div>
  <div id="chat"></div>
</main>
<script>
function quick(text) {
  document.getElementById('qInput').value = text;
  sendQ(new Event('submit'));
}
async function clearChat() {
  await fetch('/api/clear', { method: 'POST' });
  document.getElementById('chat').innerHTML = '';
}
async function sendQ(e) {
  e.preventDefault();
  const input = document.getElementById('qInput');
  const q = input.value.trim();
  if (!q) return;
  input.value = '';
  const chat = document.getElementById('chat');
  chat.insertAdjacentHTML('afterbegin', `<div class="msg user"><strong>You:</strong> ${q}</div>`);
  const res = await fetch('/api/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question: q })
  });
  const data = await res.json();
  const obs = Object.entries(data.observations || {}).map(([k, v]) =>
    `${k} (${v.status}, sources=${(v.sources || []).join(', ') || 'none'})`
  ).join(' | ');
  chat.insertAdjacentHTML('afterbegin', `
    <div class="msg bot">
      <strong>Assistant:</strong> ${data.answer}
      <div class="tools">Tools: ${obs || 'none'} · Backend: ${data.llm_backend} · Local-only: ${!data.data_left_machine}</div>
    </div>
  `);
}
</script>
</body>
</html>
"""


class HardwareHTTPServer(ThreadingHTTPServer):
    def __init__(self, server_address: tuple[str, int], assistant: HardwareAssistant) -> None:
        self.assistant = assistant
        super().__init__(server_address, HardwareHandler)


class HardwareHandler(BaseHTTPRequestHandler):
    server: HardwareHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/":
            body = WEB_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/tools":
            self._send_json(
                200,
                {
                    "tools": [
                        {
                            "name": t.name,
                            "privilege": t.privilege,
                            "commands": t.underlying_commands,
                            "description": t.description,
                        }
                        for t in self.server.assistant.registry.list_tools()
                    ]
                },
            )
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        if path == "/api/clear":
            self.server.assistant.clear_state()
            self._send_json(200, {"status": "cleared"})
            return
        if path == "/api/ask":
            data = json.loads(raw.decode("utf-8"))
            turn = self.server.assistant.ask(str(data.get("question", "")))
            self._send_json(
                200,
                {
                    "question": turn.question,
                    "tools_called": turn.tools_called,
                    "observations": {k: v.to_dict() for k, v in turn.observations.items()},
                    "answer": turn.answer,
                    "llm_backend": turn.llm_backend,
                    "data_left_machine": turn.data_left_machine,
                },
            )
            return
        self._send_json(404, {"error": "Not found"})


def serve_web_ui(assistant: HardwareAssistant, host: str = "127.0.0.1", port: int = 8001) -> None:
    httpd = HardwareHTTPServer((host, port), assistant)
    print(f"Linux Hardware Q&A Web UI listening at http://{host}:{port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        httpd.server_close()
