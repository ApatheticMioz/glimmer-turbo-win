import json
import sys
import unittest
from pathlib import Path

from aiohttp import web

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "proxy"))

import anthropic_compat_proxy as proxy_mod  # noqa: E402
from anthropic_compat_proxy import normalize  # noqa: E402


async def _call_asgi(app, method: str, path: str, body: bytes = b"",
                     headers: dict[str, str] | None = None, query: str = ""):
    hdr_list = [(k.lower().encode("latin-1"), v.encode("latin-1"))
                for k, v in (headers or {}).items()]
    if body and not any(k == b"content-type" for k, _ in hdr_list):
        hdr_list.append((b"content-type", b"application/json"))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query.encode("ascii"),
        "headers": hdr_list,
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 18020),
    }
    sent_body = False

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    status = 500
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def send(msg):
        nonlocal status
        if msg["type"] == "http.response.start":
            status = msg["status"]
            for k, v in msg.get("headers") or []:
                resp_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
        elif msg["type"] == "http.response.body":
            chunks.append(msg.get("body") or b"")

    await app(scope, receive, send)
    return status, resp_headers, b"".join(chunks)


def _parse_sse(raw: bytes) -> tuple[list[dict], bool]:
    events = []
    saw_done = False
    for line in raw.decode("utf-8").splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            saw_done = True
            continue
        events.append(json.loads(payload))
    return events, saw_done


class NormalizeTests(unittest.TestCase):
    def test_top_level_system_and_anthropic_tools(self):
        payload = {
            "model": "muse-glimmer-1.5-30b",
            "system": "You are helpful.",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            }],
        }
        out = normalize(payload)
        self.assertEqual(out["messages"][0], {"role": "system", "content": "You are helpful."})
        self.assertEqual(out["messages"][1]["role"], "user")
        self.assertEqual(out["tools"][0]["type"], "function")
        self.assertEqual(out["tools"][0]["function"]["name"], "read_file")
        self.assertEqual(out["tools"][0]["function"]["parameters"]["required"], ["path"])

    def test_system_list_blocks(self):
        payload = {
            "system": [
                {"type": "text", "text": "Rule 1.", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Rule 2."},
            ],
            "messages": [{"role": "user", "content": "ping"}],
        }
        out = normalize(payload)
        self.assertEqual(out["messages"][0], {"role": "system", "content": "Rule 1.\nRule 2."})
        self.assertEqual(out["messages"][1], {"role": "user", "content": "ping"})
        self.assertNotIn("system", out)

    def test_tool_choice_mapping(self):
        self.assertEqual(normalize({"messages": [], "tool_choice": {"type": "auto"}})["tool_choice"], "auto")
        self.assertEqual(normalize({"messages": [], "tool_choice": {"type": "any"}})["tool_choice"], "required")
        self.assertEqual(normalize({"messages": [], "tool_choice": {"type": "none"}})["tool_choice"], "none")
        out = normalize({
            "messages": [],
            "tool_choice": {"type": "tool", "name": "read_file", "disable_parallel_tool_use": True},
        })
        self.assertEqual(out["tool_choice"], {"type": "function", "function": {"name": "read_file"}})
        self.assertIs(out["parallel_tool_calls"], False)

    def test_anthropic_tool_use_and_tool_result(self):
        payload = {
            "messages": [
                {"role": "user", "content": "run it"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "call_1", "name": "bash", "input": {"command": "echo hi"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "call_1", "content": "hi\n"}
                ]},
            ]
        }
        out = normalize(payload)
        roles = [m["role"] for m in out["messages"]]
        self.assertEqual(roles, ["user", "assistant", "tool"])
        call = out["messages"][1]["tool_calls"][0]
        self.assertEqual(call["function"]["name"], "bash")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"command": "echo hi"})
        self.assertEqual(out["messages"][2]["tool_call_id"], "call_1")
        self.assertEqual(out["messages"][2]["content"], "hi\n")

    def test_parallel_tool_use_and_multiple_tool_results(self):
        payload = {
            "messages": [
                {"role": "user", "content": "check two files"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "Checking both."},
                    {"type": "tool_use", "id": "call_a", "name": "read_file", "input": {"path": "a.py"}},
                    {"type": "tool_use", "id": "call_b", "name": "read_file", "input": {"path": "b.py"}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "call_a", "content": [{"type": "text", "text": "A"}]},
                    {"type": "tool_result", "tool_use_id": "call_b", "content": [{"type": "text", "text": "B"}]},
                    {"type": "text", "text": "Now summarize."},
                ]},
            ]
        }
        out = normalize(payload)
        self.assertEqual([m["role"] for m in out["messages"]], ["user", "assistant", "tool", "tool", "user"])
        asst = out["messages"][1]
        self.assertIsNone(asst["content"])
        self.assertEqual(asst["reasoning_content"], "Checking both.")
        self.assertEqual([c["id"] for c in asst["tool_calls"]], ["call_a", "call_b"])
        self.assertEqual(out["messages"][2], {"role": "tool", "tool_call_id": "call_a", "content": "A"})
        self.assertEqual(out["messages"][3], {"role": "tool", "tool_call_id": "call_b", "content": "B"})
        self.assertEqual(out["messages"][4], {"role": "user", "content": "Now summarize."})

    def test_anthropic_image_block_to_openai_image_url(self):
        payload = {
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
                    {"type": "text", "text": "describe"},
                ],
            }]
        }
        out = normalize(payload)
        parts = out["messages"][0]["content"]
        self.assertEqual(parts[0]["type"], "image_url")
        self.assertEqual(parts[0]["image_url"]["url"], "data:image/png;base64,AAAA")

    def test_no_think_direct_answer_control(self):
        for payload in (
            {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "none"},
            {"messages": [{"role": "user", "content": "x"}], "chat_template_kwargs": {"enable_thinking": False}},
            {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "off", "enable_thinking": False},
        ):
            out = normalize(payload)
            self.assertEqual(out["reasoning_effort"], "low")
            self.assertTrue(out["chat_template_kwargs"]["no_think"])
            self.assertIs(out["chat_template_kwargs"]["enable_thinking"], False)


class ProxyRouteTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.seen_apply = []
        self.seen_comp = []
        self.seen_chat = []
        self.apply_status = 200
        self.apply_body = {"prompt": "<|start|>user<|message|>hi<|eot|><|start|>assistant to=user<|message|>"}
        self.comp_status = 200
        self.comp_stop_limit = False
        self.comp_stream_truncate = False
        self.comp_stream_error = None
        self.chat_status = 200
        self.tokens = ["Hello", ",", " world", "!"]

        async def handle_apply(request: web.Request):
            self.seen_apply.append(await request.json())
            if self.apply_status != 200:
                return web.json_response({"error": "template failed"}, status=self.apply_status)
            return web.json_response(self.apply_body)

        async def handle_completion(request: web.Request):
            req = await request.json()
            self.seen_comp.append(req)
            if self.comp_status != 200:
                return web.json_response({"error": "completion failed"}, status=self.comp_status)
            if req.get("stream"):
                resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
                await resp.prepare(request)
                for idx, tok in enumerate(self.tokens):
                    ev = {"id": "cmpl-test-1", "content": tok, "stop": False}
                    if req.get("n_probs"):
                        ev["completion_probabilities"] = [{
                            "token": tok, "logprob": -0.1,
                            "top_logprobs": [{"token": tok, "logprob": -0.1, "id": 100 + idx}],
                        }]
                    await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                if self.comp_stream_error is not None:
                    await resp.write(f"data: {json.dumps({'error': self.comp_stream_error})}\n\n".encode("utf-8"))
                    await resp.write_eof()
                    return resp
                if self.comp_stream_truncate:
                    await resp.write_eof()
                    return resp
                end_ev = {
                    "id": "cmpl-test-1",
                    "content": "",
                    "stop": True,
                    "stopped_limit": self.comp_stop_limit,
                    "stop_type": "limit" if self.comp_stop_limit else "eos",
                    "tokens_evaluated": 12,
                    "tokens_predicted": len(self.tokens),
                }
                await resp.write(f"data: {json.dumps(end_ev)}\n\n".encode("utf-8"))
                await resp.write_eof()
                return resp

            out = {
                "id": "cmpl-test-1",
                "content": "".join(self.tokens),
                "stop": not self.comp_stop_limit,
                "stopped_limit": self.comp_stop_limit,
                "stop_type": "limit" if self.comp_stop_limit else "eos",
                "tokens_evaluated": 12,
                "tokens_predicted": len(self.tokens),
            }
            if req.get("n_probs"):
                out["completion_probabilities"] = [
                    {
                        "token": tok, "logprob": -0.1,
                        "top_logprobs": [{"token": tok, "logprob": -0.1, "id": 100 + idx}],
                    }
                    for idx, tok in enumerate(self.tokens)
                ]
            return web.json_response(out)

        async def handle_chat(request: web.Request):
            req = await request.json()
            self.seen_chat.append(req)
            if self.chat_status != 200:
                return web.json_response({"error": "upstream chat error"}, status=self.chat_status)
            if req.get("stream"):
                resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
                await resp.prepare(request)
                chunk = {
                    "id": "chat-pass-1", "object": "chat.completion.chunk", "model": req.get("model"),
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                }
                await resp.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
                return resp
            return web.json_response({
                "id": "chat-pass-1", "object": "chat.completion", "model": req.get("model"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
            })

        web_app = web.Application()
        web_app.router.add_post("/apply-template", handle_apply)
        web_app.router.add_post("/completion", handle_completion)
        web_app.router.add_post("/v1/chat/completions", handle_chat)
        self.runner = web.AppRunner(web_app)
        await self.runner.setup()
        self.site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await self.site.start()
        port = self.site._server.sockets[0].getsockname()[1]
        self.prev_upstream = proxy_mod.UPSTREAM
        proxy_mod.UPSTREAM = f"http://127.0.0.1:{port}"
        await proxy_mod._startup()

    async def asyncTearDown(self):
        await proxy_mod._shutdown()
        proxy_mod.UPSTREAM = self.prev_upstream
        await self.runner.cleanup()

    async def test_no_think_stream_sse_and_nonstream_parity(self):
        base_req = {
            "model": "muse-glimmer-1.5-30b",
            "system": [{"type": "text", "text": "Be concise."}],
            "messages": [{"role": "user", "content": "Say hello."}],
            "reasoning_effort": "none",
            "logprobs": True,
            "top_logprobs": 1,
            "max_tokens": 64,
        }
        stream_req = dict(base_req, stream=True)
        status, headers, raw = await _call_asgi(
            proxy_mod.app, "POST", "/v1/chat/completions", json.dumps(stream_req).encode("utf-8")
        )
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers.get("content-type", ""))
        self.assertTrue(self.seen_comp[-1]["stream"])
        self.assertEqual(self.seen_apply[-1]["messages"][0]["content"], "Be concise.")

        events, saw_done = _parse_sse(raw)
        self.assertTrue(saw_done)
        self.assertGreaterEqual(len(events), 6)  # 4 token chunks + finish + usage
        self.assertTrue(all(e["object"] == "chat.completion.chunk" for e in events))
        self.assertEqual(events[0]["choices"][0]["delta"]["role"], "assistant")

        stream_text = "".join(
            ch["delta"].get("content", "")
            for e in events for ch in e.get("choices") or []
        )
        finishes = [
            ch["finish_reason"]
            for e in events for ch in e.get("choices") or []
            if ch.get("finish_reason") is not None
        ]
        self.assertEqual(finishes, ["stop"])
        stream_usage = next(e["usage"] for e in events if e.get("usage"))
        stream_lps = [
            item
            for e in events for ch in e.get("choices") or []
            for item in ((ch.get("logprobs") or {}).get("content") or [])
        ]

        # Compare against stream: false parity
        non_req = dict(base_req, stream=False)
        status2, headers2, raw2 = await _call_asgi(
            proxy_mod.app, "POST", "/v1/chat/completions", json.dumps(non_req).encode("utf-8")
        )
        self.assertEqual(status2, 200)
        self.assertIn("application/json", headers2.get("content-type", ""))
        self.assertFalse(self.seen_comp[-1]["stream"])
        body2 = json.loads(raw2.decode("utf-8"))
        self.assertEqual(body2["choices"][0]["message"]["content"], stream_text)
        self.assertEqual(body2["choices"][0]["finish_reason"], finishes[0])
        self.assertEqual(body2["usage"], stream_usage)
        self.assertEqual(body2["choices"][0]["logprobs"]["content"], stream_lps)

    async def test_no_think_stream_limit_and_disable_usage(self):
        self.comp_stop_limit = True
        req = {
            "model": "muse-glimmer-1.5-30b",
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": False,
            "stream": True,
            "stream_options": {"include_usage": False},
        }
        status, _, raw = await _call_asgi(
            proxy_mod.app, "POST", "/v1/chat/completions", json.dumps(req).encode("utf-8")
        )
        self.assertEqual(status, 200)
        events, saw_done = _parse_sse(raw)
        self.assertTrue(saw_done)
        finishes = [
            ch["finish_reason"]
            for e in events for ch in e.get("choices") or []
            if ch.get("finish_reason") is not None
        ]
        self.assertEqual(finishes, ["length"])
        self.assertFalse(any("usage" in e for e in events))

    async def test_passthrough_with_anthropic_shapes_and_tool_choice(self):
        req = {
            "model": "muse-glimmer-1.5-30b",
            "system": [{"type": "text", "text": "Sys."}],
            "messages": [
                {"role": "user", "content": "run"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t1", "name": "fn1", "input": {"k": 1}},
                    {"type": "tool_use", "id": "t2", "name": "fn2", "input": {"k": 2}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "r1"},
                    {"type": "tool_result", "tool_use_id": "t2", "content": "r2"},
                ]},
            ],
            "tools": [{"name": "fn1", "input_schema": {"type": "object"}},
                      {"name": "fn2", "input_schema": {"type": "object"}}],
            "tool_choice": {"type": "any"},
            "stream": True,
        }
        status, headers, raw = await _call_asgi(
            proxy_mod.app, "POST", "/v1/chat/completions", json.dumps(req).encode("utf-8")
        )
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers.get("content-type", ""))
        self.assertEqual(len(self.seen_chat), 1)
        sent = self.seen_chat[0]
        self.assertEqual(sent["tool_choice"], "required")
        self.assertEqual([m["role"] for m in sent["messages"]], ["system", "user", "assistant", "tool", "tool"])
        events, saw_done = _parse_sse(raw)
        self.assertTrue(saw_done)
        self.assertEqual(events[0]["choices"][0]["delta"]["content"], "ok")

    async def test_upstream_error_status_propagation(self):
        req_no_think = {
            "model": "muse-glimmer-1.5-30b",
            "messages": [{"role": "user", "content": "x"}],
            "reasoning_effort": "none",
            "stream": True,
        }
        self.apply_status = 422
        st1, _, b1 = await _call_asgi(
            proxy_mod.app, "POST", "/v1/chat/completions", json.dumps(req_no_think).encode("utf-8")
        )
        self.assertEqual(st1, 422)
        self.assertIn("template failed", b1.decode("utf-8"))

        self.apply_status = 200
        self.comp_status = 503
        st2, _, b2 = await _call_asgi(
            proxy_mod.app, "POST", "/v1/chat/completions", json.dumps(req_no_think).encode("utf-8")
        )
        self.assertEqual(st2, 503)
        self.assertIn("completion failed", b2.decode("utf-8"))

        req_no_think["stream"] = False
        st3, _, b3 = await _call_asgi(
            proxy_mod.app, "POST", "/v1/chat/completions", json.dumps(req_no_think).encode("utf-8")
        )
        self.assertEqual(st3, 503)
        self.assertIn("completion failed", b3.decode("utf-8"))

        self.chat_status = 400
        st4, _, b4 = await _call_asgi(
            proxy_mod.app, "POST", "/v1/chat/completions",
            json.dumps({"model": "x", "messages": [{"role": "user", "content": "x"}]}).encode("utf-8")
        )
        self.assertEqual(st4, 400)
        self.assertIn("upstream chat error", b4.decode("utf-8"))

    async def test_no_think_stream_truncated_and_error_do_not_fake_stop(self):
        req = {
            "model": "muse-glimmer-1.5-30b",
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": False,
            "stream": True,
        }
        self.comp_stream_truncate = True
        st1, _, raw1 = await _call_asgi(
            proxy_mod.app, "POST", "/v1/chat/completions", json.dumps(req).encode("utf-8")
        )
        self.assertEqual(st1, 200)
        events1, saw_done1 = _parse_sse(raw1)
        self.assertFalse(saw_done1)
        finishes1 = [
            ch["finish_reason"]
            for e in events1 for ch in e.get("choices") or []
            if ch.get("finish_reason") is not None
        ]
        self.assertEqual(finishes1, [])
        self.assertTrue(any("error" in e for e in events1))

        self.comp_stream_truncate = False
        self.comp_stream_error = {"message": "kv cache exhausted", "code": 500}
        st2, _, raw2 = await _call_asgi(
            proxy_mod.app, "POST", "/v1/chat/completions", json.dumps(req).encode("utf-8")
        )
        self.assertEqual(st2, 200)
        events2, saw_done2 = _parse_sse(raw2)
        self.assertFalse(saw_done2)
        finishes2 = [
            ch["finish_reason"]
            for e in events2 for ch in e.get("choices") or []
            if ch.get("finish_reason") is not None
        ]
        self.assertEqual(finishes2, [])
        err_events = [e["error"] for e in events2 if "error" in e]
        self.assertEqual(len(err_events), 1)
        self.assertIn("kv cache exhausted", err_events[0]["message"])


if __name__ == "__main__":
    unittest.main()
