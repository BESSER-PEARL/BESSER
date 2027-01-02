"""An OpenAI-compatible server on 127.0.0.1 that answers from a script, for the commands that call a language model.

The command under test runs whole: argument parsing, the real ``openai`` SDK over a real socket, the real
orchestrator, its checks and its repairs. Only the model's answers are scripted (``run_transport.ScriptedModel``).
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tests.spec_driven_agent.run_transport import ScriptedModel, Step


class Script(ScriptedModel):
    """Answers the planning calls, then plays ``steps``, then says it is done."""

    def __init__(self, steps=(), tasks=("Add the health endpoint",), on_agent_turn=None):
        super().__init__("", list(steps), list(tasks))
        self.on_agent_turn = on_agent_turn

    def reply(self, kind):
        if kind == "phase2":
            if self.on_agent_turn:
                self.on_agent_turn()
            self.phase2 = self.phase2 or [Step(text="Done.")]
        return super().reply(kind)


class FakeModelServer:
    """``with FakeModelServer(Script(...)) as server``: ``server.url`` is the endpoint's address."""

    def __init__(self, script=None, error=None):
        self.script = script or Script()
        self.error = error  # (status, message): every request is refused with it
        self.requests = []  # (Authorization header, body)
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 (the base class's name)
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.headers.get("Authorization"), body))
                outer._answer(self, body)

            def log_message(self, *_args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/v1"

    def __enter__(self):
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_exc):
        self._server.shutdown()
        self._server.server_close()

    def _answer(self, handler, body):
        if self.error:
            status, message = self.error
            self._send(handler, status, "application/json", json.dumps({"error": {"message": message}}))
            return
        step = self.script.reply(self.script.classify([t["function"]["name"] for t in body.get("tools") or []]))
        number = len(self.requests)
        calls = [{"id": f"call_{number}_{index}", "type": "function",
                  "function": {"name": name, "arguments": json.dumps(arguments)}}
                 for index, (name, arguments) in enumerate(step.calls)]
        finish = "tool_calls" if calls else "stop"
        usage = {"prompt_tokens": step.usage.input, "completion_tokens": step.usage.output,
                 "total_tokens": step.usage.input + step.usage.output}
        common = {"id": f"answer-{number}", "created": 0, "model": body["model"]}
        if not body.get("stream"):
            message = {"role": "assistant", "content": step.text or None, "tool_calls": calls or None}
            self._send(handler, 200, "application/json", json.dumps({
                **common, "object": "chat.completion", "usage": usage,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}]}))
            return
        delta = {"role": "assistant", "content": step.text or None,
                 "tool_calls": [{"index": index, **call} for index, call in enumerate(calls)] or None}
        chunks = [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                  {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
                  {"choices": [], "usage": usage}]
        self._send(handler, 200, "text/event-stream", "".join(
            f"data: {json.dumps({**common, 'object': 'chat.completion.chunk', **chunk})}\n\n" for chunk in chunks)
            + "data: [DONE]\n\n")

    @staticmethod
    def _send(handler, status, content_type, text):
        content = text.encode()
        try:
            handler.send_response(status)
            handler.send_header("Content-Type", content_type)
            handler.send_header("Content-Length", str(len(content)))
            handler.end_headers()
            handler.wfile.write(content)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the client was cancelled while it waited
