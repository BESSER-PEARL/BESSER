"""Provider reliability on the Spec-Driven execution path (audit, December 2026).

Each test drives the real provider adapter (the official ``anthropic`` /
``openai`` SDK over an ``httpx.MockTransport``, so the SDK's own parsing and
stream accumulation run) or the real Phase 2 loop, with scripted replies. No
key, no network. Every test here failed against the audited revision, except
the fixture sanity check and the two cancel guards (a cancel before the read
loop registers, a cancel during a blocked read), which pin behaviour that held.
"""

import json
import socket
import threading

import anthropic
import httpx
import openai
import pytest

from besser.BUML.metamodel.structural import Class, DomainModel, PrimitiveDataType, Property
from besser.spec_driven_agent.agent.tools import INVALID_ARGUMENTS_KEY
from besser.spec_driven_agent.errors import (
    ContextWindowExceeded,
    DeadlineReached,
    RequestRejectedError,
    UpstreamLLMError,
)
from besser.spec_driven_agent.execution.deadline import CANCELLED, Deadline, under_deadline
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.providers import llm_client
from besser.spec_driven_agent.providers.llm_client import ClaudeLLMClient, MistralProvider, OpenAIProvider

TOOLS = [
    {"name": "read_file", "description": "Read a file.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "write_file", "description": "Write a file.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                      "required": ["path", "content"]}},
]
MESSAGES = [{"role": "user", "content": "Build it"}]
SSE = {"content-type": "text/event-stream"}


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch):
    monkeypatch.setattr(llm_client.time, "sleep", lambda seconds: None)


class _Body(httpx.SyncByteStream):
    """A response body sent in ``chunks``, optionally broken by ``error`` afterwards."""

    def __init__(self, chunks, error=None):
        self._chunks, self._error = chunks, error

    def __iter__(self):
        for chunk in self._chunks:
            yield chunk.encode()
        if self._error is not None:
            raise self._error


def _replies(*responses):
    """A transport handler answering each request with the next scripted response."""
    sent: list[dict] = []
    queue = list(responses)

    def handler(request):
        sent.append(json.loads(request.content))
        return queue.pop(0) if len(queue) > 1 else queue[0]
    handler.sent = sent
    return handler


def _claude(handler, model="claude-opus-5-5"):
    client = ClaudeLLMClient(api_key="sk-ant-test", model=model)
    client._client = anthropic.Anthropic(api_key="sk-ant-test", max_retries=0,
                                         http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return client


def _openai(handler, cls=OpenAIProvider, model="gpt-4o"):
    client = cls(api_key="sk-test", model=model)
    client._client = openai.OpenAI(api_key="sk-test", max_retries=0, base_url="https://api.openai.com/v1",
                                   http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return client


# --- wire formats ----------------------------------------------------------------------------------------------

def _anthropic_sse(blocks, stop_reason, usage=True):
    start = {"type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "content": [],
        "stop_reason": None, "stop_sequence": None,
        **({"usage": {"input_tokens": 1200, "output_tokens": 1}} if usage else {})}}
    events = [start, *blocks,
              {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None},
               "usage": {"output_tokens": 40}},
              {"type": "message_stop"}]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


def _anthropic_text(*parts):
    return [{"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            *({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": p}} for p in parts),
            {"type": "content_block_stop", "index": 0}]


def _anthropic_message(stop_reason="end_turn", text="ok", usage=True):
    body = {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": text}], "stop_reason": stop_reason, "stop_sequence": None}
    if usage:
        body["usage"] = {"input_tokens": 1200, "output_tokens": 40}
    return httpx.Response(200, json=body)


def _openai_sse(*chunks, done=True):
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + ("data: [DONE]\n\n" if done else "")


def _chunk(delta, finish=None):
    return {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def _openai_completion(tool_calls=None, content=None, finish="tool_calls", choices=True):
    message = {"role": "assistant", "content": content, **({"tool_calls": tool_calls} if tool_calls else {})}
    return httpx.Response(200, json={
        "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "gpt-4o",
        "choices": [{"index": 0, "finish_reason": finish, "message": message}] if choices else [],
        "usage": {"prompt_tokens": 1200, "completion_tokens": 40, "total_tokens": 1240}})


def _call(call_id, name, arguments):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def _done(events):
    return next(e for e in events if e["type"] == "message_done")


def _tool_blocks(content):
    return [b for b in content if getattr(b, "type", None) == "tool_use"]


# --- 1. Non-object tool arguments crash Phase 2 -----------------------------------------------------------------

NON_OBJECT_ARGUMENTS = {
    "json string of the object": json.dumps(json.dumps({"path": "app.py"})),
    "array": json.dumps([{"path": "app.py"}]),
    "number": "1",
}


@pytest.mark.parametrize("arguments", NON_OBJECT_ARGUMENTS.values(), ids=NON_OBJECT_ARGUMENTS.keys())
def test_openai_arguments_that_are_not_an_object_reach_the_loop_as_an_object(arguments):
    """``json.loads`` of the arguments may give a str, list or number; the block's
    ``input`` was set to it as is, although every consumer expects a dict."""
    client = _openai(_replies(_openai_completion([_call("call_1", "read_file", arguments)])))
    [block] = _tool_blocks(client.chat("sys", MESSAGES, TOOLS)["content"])
    assert isinstance(block.input, dict)


@pytest.mark.parametrize("arguments", NON_OBJECT_ARGUMENTS.values(), ids=NON_OBJECT_ARGUMENTS.keys())
def test_phase2_survives_a_tool_call_whose_arguments_are_not_an_object(tmp_path, arguments):
    """The executor answers the call ("must be a JSON object"), but the call is
    logged with its raw input and ``_written_paths`` then calls ``.get`` on it:
    AttributeError, and the whole run fails."""
    handler = _replies(_openai_completion([_call("call_1", "read_file", arguments)]),
                       _openai_completion(content="done", finish="stop"))
    client = _openai(handler)
    item = Class(name="Item")
    item.attributes = {Property(name="name", type=PrimitiveDataType("str"))}
    orchestrator = LLMOrchestrator(
        llm_client=client, domain_model=DomainModel(name="Shop", types={item}), output_dir=str(tmp_path),
        use_streaming=False, enable_tracing=False, enable_checkpointing=False, enable_requirements_ledger=False)
    orchestrator._resume_messages = [{"role": "user", "content": "Build it"}]

    orchestrator._run_phase2("Build it")

    assert len(handler.sent) == 2
    tool_message = next(m for m in handler.sent[1]["messages"] if m["role"] == "tool")
    assert tool_message["tool_call_id"] == "call_1"
    if arguments != NON_OBJECT_ARGUMENTS["json string of the object"]:  # that one decodes and runs
        assert "was not run" in tool_message["content"] and "Resend" in tool_message["content"]


def test_claude_tool_input_that_is_not_an_object_reaches_the_loop_as_an_error_object():
    """The Anthropic SDK builds response models without validation, so a
    gateway's ``input: [..]`` reached the loop as a list."""
    body = {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": [{"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": ["app.py"]}],
            "stop_reason": "tool_use", "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 5}}
    client = _claude(_replies(httpx.Response(200, json=body)))
    [block] = _tool_blocks(client.chat("sys", MESSAGES, TOOLS)["content"])
    assert set(block.input) == {INVALID_ARGUMENTS_KEY} and "an array" in block.input[INVALID_ARGUMENTS_KEY]


# --- 2. Streamed parallel calls without a distinct index are merged ---------------------------------------------

@pytest.mark.parametrize("indexes", [(None, None), (0, 0)], ids=["no index", "index reused"])
def test_openai_stream_keeps_two_calls_that_do_not_carry_distinct_indexes(indexes):
    """Some OpenAI-compatible servers send each complete call in one delta with no
    ``index`` (or index 0 every time) and a new id. Accumulating by index alone
    joins them: the first call disappears and the survivor's arguments are
    '{..}{..}', which the executor rejects."""
    def delta(index, call_id, path):
        return {"tool_calls": [{"index": index, "id": call_id, "type": "function",
                                "function": {"name": "read_file", "arguments": json.dumps({"path": path})}}]}
    body = _openai_sse(_chunk({"role": "assistant", **delta(indexes[0], "call_a", "a.py")}),
                       _chunk(delta(indexes[1], "call_b", "b.py")), _chunk({}, finish="tool_calls"))
    client = _openai(_replies(httpx.Response(200, headers=SSE, stream=_Body([body]))))

    done = _done(list(client.chat_stream("sys", MESSAGES, TOOLS)))

    assert [(b.id, b.input) for b in _tool_blocks(done["content"])] == [
        ("call_a", {"path": "a.py"}), ("call_b", {"path": "b.py"})]


# --- 3. A stream cut without finish_reason is reported as a complete reply ---------------------------------------

def test_openai_stream_that_ends_without_a_finish_reason_is_not_a_complete_reply():
    """A proxy that closes the event stream mid-answer (no finish_reason, no
    [DONE]) produced ``end_turn``: Phase 2 took half an answer as the model's
    final word. Retrying the request or reporting it incomplete are both fine."""
    cut = _openai_sse(_chunk({"role": "assistant", "content": "I will now add the"}), done=False)
    full = _openai_sse(_chunk({"role": "assistant", "content": "All tasks are complete."}),
                       _chunk({}, finish="stop"))
    handler = _replies(httpx.Response(200, headers=SSE, stream=_Body([cut])),
                       httpx.Response(200, headers=SSE, stream=_Body([full])))
    client = _openai(handler)

    try:
        done = _done(list(client.chat_stream("sys", MESSAGES, TOOLS)))
    except llm_client.UpstreamLLMError:
        return  # reported as a failed call: acceptable
    texts = [b.text for b in done["content"] if getattr(b, "type", None) == "text"]
    assert done["stop_reason"] != "end_turn" or texts == ["All tasks are complete."]


# --- 4. Anthropic replies without usage escape the cost cap ------------------------------------------------------

def test_claude_reply_without_usage_is_still_charged_to_the_run():
    """``UsageTracker.record(None)`` returns early: the call is not counted and
    costs $0, so the cost cap never trips on an Anthropic-compatible endpoint
    that omits usage. The OpenAI adapter estimates such a call instead."""
    client = _claude(_replies(_anthropic_message(usage=False)))

    client.chat("sys", MESSAGES, TOOLS)

    assert client.usage.api_calls == 1
    assert client.usage.estimated_token_calls == 1
    assert client.usage.estimated_cost > 0


def test_claude_stream_without_usage_still_returns_the_reply():
    """The SDK's stream accumulator dereferences ``usage`` from message_start;
    without it the turn fails as 'streaming failed', although the reply arrived."""
    body = _anthropic_sse(_anthropic_text("All done."), "end_turn", usage=False)
    client = _claude(_replies(httpx.Response(200, headers=SSE, stream=_Body([body]))))

    done = _done(list(client.chat_stream("sys", MESSAGES, TOOLS)))

    assert done["stop_reason"] == "end_turn"
    assert client.usage.api_calls == 1


# --- 5. model_context_window_exceeded ends the run as an API error -----------------------------------------------

@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
def test_claude_context_window_stop_goes_to_context_recovery(stream):
    """Claude 4.5+ stops with ``model_context_window_exceeded`` when input plus
    output reach the window. The adapter passed it through and both loops ended
    on 'unexpected stop_reason'; the overflow recovery (compact once, retry)
    only runs on ``ContextWindowExceeded``. Mapping it to output truncation
    (``max_tokens``) would also be acceptable."""
    if stream:
        body = _anthropic_sse(_anthropic_text("partial"), "model_context_window_exceeded")
        client = _claude(_replies(httpx.Response(200, headers=SSE, stream=_Body([body]))))
        call = lambda: _done(list(client.chat_stream("sys", MESSAGES, TOOLS)))  # noqa: E731
    else:
        client = _claude(_replies(_anthropic_message("model_context_window_exceeded", "partial")))
        call = lambda: client.chat("sys", MESSAGES, TOOLS)  # noqa: E731
    try:
        result = call()
    except ContextWindowExceeded:
        return
    assert result["stop_reason"] == "max_tokens"


# --- 6. A retried stream repeats the text already shown ----------------------------------------------------------

def _anthropic_stream_reset_then_ok():
    good = _anthropic_sse(_anthropic_text("Hello ", "world"), "end_turn")
    marker = "event: content_block_delta"
    head, first, _rest = good.split(marker, 2)
    broken = httpx.Response(200, headers=SSE, stream=_Body([head + marker + first], httpx.ReadError("reset")))
    return _claude(_replies(broken, httpx.Response(200, headers=SSE, stream=_Body([good]))))


def _openai_stream_reset_then_ok():
    first = _openai_sse(_chunk({"role": "assistant", "content": "Hello "}), done=False)
    good = _openai_sse(_chunk({"role": "assistant", "content": "Hello "}), _chunk({"content": "world"}),
                       _chunk({}, finish="stop"))
    broken = httpx.Response(200, headers=SSE, stream=_Body([first], httpx.RemoteProtocolError("peer closed")))
    return _openai(_replies(broken, httpx.Response(200, headers=SSE, stream=_Body([good]))))


@pytest.mark.parametrize("make_client", [_anthropic_stream_reset_then_ok, _openai_stream_reset_then_ok],
                         ids=["anthropic", "openai"])
def test_streamed_text_matches_the_reply_after_a_retried_stream(make_client):
    """A connection reset mid-stream is retried inside ``chat_stream``, but the
    deltas of the failed attempt were already yielded (to ``on_text`` and the
    SSE stream): the user sees 'Hello Hello world'."""
    events = list(make_client().chat_stream("sys", MESSAGES, TOOLS))
    shown = "".join(e["text"] for e in events if e["type"] == "text_delta")
    final = "".join(b.text for b in _done(events)["content"] if getattr(b, "type", None) == "text")
    assert final == "Hello world"
    assert shown == final


# --- 7. Mistral's context-length stop is an API error, not truncation --------------------------------------------

def test_mistral_model_length_stop_is_treated_as_truncation():
    """Mistral's finish_reason enum has ``model_length`` (the context window cut
    the output) beside ``length``; it fell through to 'unexpected stop_reason'
    in both loops instead of the truncation recovery."""
    client = _openai(_replies(_openai_completion(content="def f(", finish="model_length")),
                     cls=MistralProvider, model="mistral-large-latest")
    assert client.chat("sys", MESSAGES, TOOLS)["stop_reason"] in ("length", "max_tokens")


# --- 8. A 200 with no choices is a terminal "request rejected" ---------------------------------------------------

def test_openai_reply_without_choices_is_retried():
    """Gateways answer an upstream failure with HTTP 200, an error object and
    ``choices: []``. ``response.choices[0]`` raised IndexError, which was
    classified as RequestRejectedError: no retry, no fallback, phase over."""
    handler = _replies(_openai_completion(choices=False), _openai_completion(content="ok", finish="stop"))
    client = _openai(handler)
    try:
        result = client.chat("sys", MESSAGES, TOOLS)
    except RequestRejectedError as exc:
        pytest.fail(f"a transient empty reply ended the call as rejected: {exc}")
    assert result["stop_reason"] == "end_turn"
    assert len(handler.sent) == 2


# --- 9. Duplicate tool-call ids are replayed as they came ----------------------------------------------------------

def test_openai_duplicate_tool_call_ids_in_one_reply_are_made_unique():
    """Two calls with one id get two results with that id; the replayed request
    cannot pair them, and the web worker correlates tool events by this id."""
    client = _openai(_replies(_openai_completion([_call("call_0", "read_file", '{"path": "a.py"}'),
                                                  _call("call_0", "read_file", '{"path": "b.py"}')])))
    ids = [b.id for b in _tool_blocks(client.chat("sys", MESSAGES, TOOLS)["content"])]
    assert len(ids) == 2 and len(set(ids)) == 2


def test_scripted_fixture_sanity():
    """The fixtures themselves: a well-formed reply passes through both adapters."""
    claude = _claude(_replies(_anthropic_message()))
    assert claude.chat("sys", MESSAGES, TOOLS)["stop_reason"] == "end_turn"
    assert claude.usage.api_calls == 1
    gpt = _openai(_replies(_openai_completion([_call("call_1", "read_file", '{"path": "a.py"}')])))
    [block] = _tool_blocks(gpt.chat("sys", MESSAGES, TOOLS)["content"])
    assert block.input == {"path": "a.py"}


# --- Bounds: a reply that never completes is retried, then reported ---------------------------------------------

def test_openai_stream_that_is_always_cut_fails_after_the_retry_budget():
    # A partial call: a text-only reply is taken on the last attempt (see below).
    cut = _openai_sse(_chunk({"role": "assistant", **_call_delta('{"path": "a.')}), done=False)
    handler = _replies(*(httpx.Response(200, headers=SSE, stream=_Body([cut])) for _ in range(6)))
    client = _openai(handler)
    with pytest.raises(UpstreamLLMError) as caught:
        list(client.chat_stream("sys", MESSAGES, TOOLS))
    assert not isinstance(caught.value, RequestRejectedError)
    assert len(handler.sent) == 5  # the default budget: one call and four retries


def _call_delta(arguments, name="read_file"):
    return {"tool_calls": [{"index": 0, "id": "call_a", "type": "function",
                            "function": {"name": name, "arguments": arguments}}]}


def test_openai_stream_of_whole_calls_without_a_finish_reason_is_a_tool_turn():
    """Gateways and local servers that never send finish_reason keep working
    when every call they streamed is whole."""
    body = _openai_sse(_chunk({"role": "assistant", **_call_delta('{"path": "a.py"}')}))
    handler = _replies(httpx.Response(200, headers=SSE, stream=_Body([body])))
    done = _done(list(_openai(handler).chat_stream("sys", MESSAGES, TOOLS)))
    assert done["stop_reason"] == "tool_use"
    assert [b.input for b in _tool_blocks(done["content"])] == [{"path": "a.py"}]
    assert len(handler.sent) == 1


@pytest.mark.parametrize("arguments, name", [('{"path": "a.', "read_file"), ('["a.py"]', "read_file"),
                                             ('{"path": "a.py"}', "")],
                         ids=["cut arguments", "not an object", "no name"])
def test_openai_stream_with_a_partial_call_and_no_finish_reason_is_retried(arguments, name):
    cut = _openai_sse(_chunk({"role": "assistant", **_call_delta(arguments, name)}), done=False)
    full = _openai_sse(_chunk({"role": "assistant", **_call_delta('{"path": "a.py"}')}),
                       _chunk({}, finish="tool_calls"))
    handler = _replies(httpx.Response(200, headers=SSE, stream=_Body([cut])),
                       httpx.Response(200, headers=SSE, stream=_Body([full])))
    done = _done(list(_openai(handler).chat_stream("sys", MESSAGES, TOOLS)))
    assert len(handler.sent) == 2
    assert [b.input for b in _tool_blocks(done["content"])] == [{"path": "a.py"}]


def test_openai_reply_that_never_has_choices_fails_as_upstream_not_rejected():
    handler = _replies(_openai_completion(choices=False))
    client = _openai(handler)
    with pytest.raises(UpstreamLLMError) as caught:
        client.chat("sys", MESSAGES, TOOLS)
    assert not isinstance(caught.value, RequestRejectedError)
    assert len(handler.sent) == 5


def test_a_retry_that_answers_differently_is_not_streamed_over_the_shown_text():
    """The editor has no event that takes text back: when the retry says
    something else, the shown text stops where it was (no repetition) and the
    loop still gets the retry's whole reply."""
    cut = _openai_sse(_chunk({"role": "assistant", "content": "I will now add the"}), done=False)
    full = _openai_sse(_chunk({"role": "assistant", "content": "All tasks are complete."}),
                       _chunk({}, finish="stop"))
    client = _openai(_replies(httpx.Response(200, headers=SSE, stream=_Body([cut])),
                              httpx.Response(200, headers=SSE, stream=_Body([full]))))
    events = list(client.chat_stream("sys", MESSAGES, TOOLS))
    assert "".join(e["text"] for e in events if e["type"] == "text_delta") == "I will now add the"
    assert [b.text for b in _done(events)["content"]] == ["All tasks are complete."]


# --- 11. A cancel must stop a streaming read, whatever moment it arrives -----------------------------------------

class _SocketStream:
    """A streaming response over one end of a socket pair, exposed the way
    ``_stream_socket`` finds an httpx response's socket."""

    def __init__(self):
        self.sock, self.peer = socket.socketpair()
        self.closed_by: list[str] = []
        sock = self.sock

        class _NetworkStream:
            def get_extra_info(self, name):
                return sock if name == "socket" else None

        self.response = type("Response", (), {"extensions": {"network_stream": _NetworkStream()}})()

    def close(self):
        self.closed_by.append(threading.current_thread().name)
        self.sock.close()

    def chunks(self):
        while True:
            data = self.sock.recv(64)
            if not data:
                raise httpx.RemoteProtocolError("peer closed connection")
            yield data


class _Run:
    def __init__(self, deadline):
        self.deadline = deadline

    @under_deadline
    def call(self, fn):
        return fn()


def test_a_stop_from_another_thread_shuts_the_socket_but_leaves_its_descriptor():
    """Root cause of a cancel that took 300 s under a loaded run: the cancelling
    thread closed the response, which frees the socket's descriptor while the
    reading thread may be about to wait on that number; reused by another
    socket, the read then waited out the whole per-read timeout. A shut-down
    socket wakes the reader and fails every later read; the reader closes it."""
    stream = _SocketStream()
    guard = llm_client._StreamGuard(stream, Deadline(lambda: None))

    stopper = threading.Thread(target=guard.stop, args=(CANCELLED,), name="canceller")
    stopper.start()
    stopper.join()

    assert stream.closed_by == []
    assert stream.sock.fileno() != -1
    assert stream.sock.recv(1) == b""  # a read returns at once instead of waiting


def test_a_cancel_before_the_stream_is_guarded_still_stops_it():
    """A cancel that lands after the request returned but before the read loop
    registered its stop is not lost."""
    stream = _SocketStream()
    deadline = Deadline(lambda: None)
    deadline.cancel()

    with pytest.raises(DeadlineReached) as info:
        _Run(deadline).call(lambda: list(llm_client._guarded(stream.chunks(), stream)))

    assert info.value.cancelled


def test_a_cancel_ends_a_read_that_waits_for_data():
    stream = _SocketStream()
    deadline = Deadline(lambda: None)
    outcome: dict = {}

    def read():
        try:
            _Run(deadline).call(lambda: list(llm_client._guarded(stream.chunks(), stream)))
        except DeadlineReached as exc:
            outcome["cancelled"] = exc.cancelled

    reader = threading.Thread(target=read)
    reader.start()
    stream.peer.sendall(b"first chunk")  # the reader then waits for the next one
    deadline.cancel()
    reader.join(5)

    assert not reader.is_alive() and outcome == {"cancelled": True}


# --- Review fixes (December 2026) --------------------------------------------------------------------------------

NO_ARGUMENT_TOOLS = TOOLS + [{"name": "list_files", "description": "List files.",
                              "input_schema": {"type": "object", "properties": {}}}]


def test_openai_stream_with_a_new_id_on_every_argument_chunk_is_one_call():
    """A gateway that re-mints the id on every argument chunk of ONE call at index 0:
    splitting on an id change shattered it into three calls with cut arguments."""
    parts = ['{"pa', 'th": "a', '.py"}']
    chunks = [_chunk({"role": "assistant", "tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                                           "function": {"name": "read_file", "arguments": parts[0]}}]})]
    chunks += [_chunk({"tool_calls": [{"index": 0, "id": f"call_{n}", "type": "function",
                                       "function": {"arguments": part}}]}) for n, part in enumerate(parts[1:], 2)]
    body = _openai_sse(*chunks, _chunk({}, finish="tool_calls"))
    client = _openai(_replies(httpx.Response(200, headers=SSE, stream=_Body([body]))))

    done = _done(list(client.chat_stream("sys", MESSAGES, TOOLS)))

    assert [(b.name, b.input) for b in _tool_blocks(done["content"])] == [("read_file", {"path": "a.py"})]


def test_openai_reply_without_choices_names_the_gateway_error_redacted():
    """The gateway's error object was dropped: the run said only 'no choices'."""
    key = "sk-proj-" + "Q7x" * 16
    body = {"id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "gpt-4o", "choices": [],
            "error": {"message": f"upstream overloaded (key {key})", "code": 529}}
    client = _openai(_replies(httpx.Response(200, json=body)))
    with pytest.raises(UpstreamLLMError) as caught:
        client.chat("sys", MESSAGES, TOOLS)
    assert "upstream overloaded" in str(caught.value) and key not in str(caught.value)


def test_openai_no_argument_call_sent_as_empty_arguments_is_a_whole_call():
    """``arguments: ""`` is how some servers send a call to a tool without parameters.
    Without a finish_reason the stream was retried as cut; with one (and on the
    non-streaming path) the call reached the executor as invalid arguments."""
    no_finish = _openai_sse(_chunk({"role": "assistant", **_call_delta("", name="list_files")}))
    handler = _replies(httpx.Response(200, headers=SSE, stream=_Body([no_finish])))
    done = _done(list(_openai(handler).chat_stream("sys", MESSAGES, NO_ARGUMENT_TOOLS)))
    assert len(handler.sent) == 1 and done["stop_reason"] == "tool_use"
    assert [(b.name, b.input) for b in _tool_blocks(done["content"])] == [("list_files", {})]

    client = _openai(_replies(_openai_completion([_call("call_1", "list_files", "")])))
    assert [b.input for b in _tool_blocks(client.chat("sys", MESSAGES, NO_ARGUMENT_TOOLS)["content"])] == [{}]


def test_openai_text_reply_from_a_server_that_never_sends_finish_reason_is_taken_on_the_last_attempt(caplog):
    """Such servers worked before the cut-stream check: their text reply is retried as
    possibly cut, and on the last attempt it is the turn (with a warning), not a failure."""
    reply = _openai_sse(_chunk({"role": "assistant", "content": "All tasks are complete."}))
    handler = _replies(*(httpx.Response(200, headers=SSE, stream=_Body([reply])) for _ in range(6)))
    with caplog.at_level("WARNING"):
        done = _done(list(_openai(handler).chat_stream("sys", MESSAGES, TOOLS)))
    assert len(handler.sent) == 5  # earlier attempts still retry
    assert done["stop_reason"] == "end_turn"
    assert [b.text for b in done["content"]] == ["All tasks are complete."]
    assert any("finish_reason" in r.getMessage() for r in caplog.records if r.levelname == "WARNING")


def test_claude_stream_without_usage_on_message_delta_keeps_the_real_input_count():
    """Only message_delta lacks usage: message_start's real input count (1,200) was
    discarded and the whole call estimated from characters."""
    body = _anthropic_sse(_anthropic_text("All done."), "end_turn")
    body = body.replace(', "usage": {"output_tokens": 40}', "")
    assert '"output_tokens": 40' not in body, "fixture: message_delta without usage"
    client = _claude(_replies(httpx.Response(200, headers=SSE, stream=_Body([body]))))

    _done(list(client.chat_stream("sys", MESSAGES, TOOLS)))

    assert client.usage.input_tokens == 1200
    assert client.usage.output_tokens > 0 and client.usage.estimated_token_calls == 1
