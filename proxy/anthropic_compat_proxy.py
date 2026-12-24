#!/usr/bin/env python3
"""legacy mixed-client-shaped compatibility proxy for glimmer-turbo llama-server.

Listens on 127.0.0.1:18020 and forwards to llama-server upstream (127.0.0.1:18030),
translating the captured legacy mixed-client request shapes:
  - top-level `system` -> leading system message
  - Anthropic tools {name, description, input_schema} -> OpenAI ToolSpec
  - Anthropic assistant tool_use / user tool_result / image blocks -> OpenAI messages
  - reasoning_effort none/off/minimal or enable_thinking=false -> reasoning_effort=low +
    chat_template_kwargs.no_think=true, handled by glimmer-compat.jinja (direct answer prefill)
Streaming SSE is passed through byte-for-byte. All other routes are proxied unchanged.
"""
from __future__ import annotations
import argparse, json, sys, time
from typing import Any

import aiohttp
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse

UPSTREAM = "http://127.0.0.1:18030"
_session: aiohttp.ClientSession | None = None
app = FastAPI(title="glimmer-anthropic-compat-proxy")


def _image_url(block: dict) -> str | None:
    src = block.get("source")
    if isinstance(src, dict):
        typ = src.get("type")
        if typ == "base64" and src.get("data"):
            return f"data:{src.get('media_type', 'image/png')};base64,{src['data']}"
        if typ == "url" and src.get("url"):
            return src["url"]
    if block.get("type") == "image_url":
        iu = block.get("image_url")
        if isinstance(iu, dict):
            return iu.get("url")
        if isinstance(iu, str):
            return iu
    return None


def _openai_content(content: Any) -> Any:
    if not isinstance(content, list):
        return content
    parts = []
    for b in content:
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "text":
            parts.append({"type": "text", "text": str(b.get("text") or "")})
        elif t == "image":
            url = _image_url(b)
            if url:
                parts.append({"type": "image_url", "image_url": {"url": url}})
        elif t == "image_url":
            url = _image_url(b)
            if url:
                parts.append({"type": "image_url", "image_url": {"url": url}})
    if len(parts) == 1 and parts[0]["type"] == "text":
        return parts[0]["text"]
    return parts


def _tool_result_content(rc: Any) -> Any:
    if isinstance(rc, str):
        return rc
    if isinstance(rc, list):
        texts = []
        parts = []
        for x in rc:
            if not isinstance(x, dict):
                texts.append(str(x))
                continue
            if x.get("type") == "text":
                texts.append(str(x.get("text") or ""))
                parts.append({"type": "text", "text": str(x.get("text") or "")})
            elif x.get("type") == "image":
                url = _image_url(x)
                if url:
                    parts.append({"type": "image_url", "image_url": {"url": url}})
        if any(p["type"] == "image_url" for p in parts):
            return parts
        return "".join(texts)
    if rc is None:
        return ""
    return json.dumps(rc, ensure_ascii=False)


def _extract_system_text(system: Any) -> str | None:
    if isinstance(system, str):
        return system if system.strip() else None
    if isinstance(system, list):
        parts = []
        for b in system:
            if isinstance(b, str) and b:
                parts.append(b)
            elif isinstance(b, dict) and b.get("type") in (None, "text"):
                t = b.get("text")
                if isinstance(t, str) and t:
                    parts.append(t)
        joined = "\n".join(parts)
        return joined if joined.strip() else None
    return None


def normalize(data: dict) -> dict:
    data = dict(data)
    # top-level Seppia/llama.cpp/Anthropic system field (string or list of text blocks)
    sys_text = _extract_system_text(data.get("system"))
    if sys_text is not None:
        msgs = list(data.get("messages") or [])
        if not msgs or not isinstance(msgs[0], dict) or msgs[0].get("role") != "system":
            msgs.insert(0, {"role": "system", "content": sys_text})
        data["messages"] = msgs
        data.pop("system", None)

    # Anthropic tools
    tools = data.get("tools")
    if isinstance(tools, list):
        norm = []
        for t in tools:
            if isinstance(t, dict) and "function" not in t and "name" in t:
                params = t.get("input_schema") or t.get("parameters") or {"type": "object", "properties": {}}
                norm.append({"type": "function", "function": {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "parameters": params,
                }})
            else:
                norm.append(t)
        data["tools"] = norm

    # Anthropic tool_choice -> OpenAI tool_choice
    tc = data.get("tool_choice")
    if isinstance(tc, dict) and "function" not in tc:
        tct = tc.get("type")
        if tct == "auto":
            data["tool_choice"] = "auto"
        elif tct == "any":
            data["tool_choice"] = "required"
        elif tct == "none":
            data["tool_choice"] = "none"
        elif tct == "tool" and tc.get("name"):
            data["tool_choice"] = {"type": "function", "function": {"name": tc["name"]}}
        if tc.get("disable_parallel_tool_use") is True and "parallel_tool_calls" not in data:
            data["parallel_tool_calls"] = False

    # Anthropic message content blocks
    msgs = data.get("messages")
    if isinstance(msgs, list):
        out_msgs = []
        for m in msgs:
            if not isinstance(m, dict):
                out_msgs.append(m)
                continue
            role = m.get("role")
            content = m.get("content")
            if role == "assistant" and isinstance(content, list):
                texts, think_texts, calls = [], [], []
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    btype = b.get("type")
                    if btype == "tool_use":
                        inp = b.get("input")
                        args_str = inp if isinstance(inp, str) else json.dumps(
                            inp if inp is not None else {}, ensure_ascii=False)
                        calls.append({
                            "id": b.get("id") or f"call_{len(calls)}",
                            "type": "function",
                            "function": {"name": b.get("name", ""), "arguments": args_str},
                        })
                    elif btype == "thinking":
                        tval = b.get("thinking") or b.get("text")
                        if tval:
                            think_texts.append(str(tval))
                    elif btype in (None, "text"):
                        texts.append(str(b.get("text") or b.get("content") or ""))
                nm = dict(m)
                if think_texts and not nm.get("reasoning_content"):
                    nm["reasoning_content"] = "".join(think_texts)
                if texts or not calls:
                    nm["content"] = "".join(texts)
                else:
                    nm["content"] = None
                if calls:
                    nm["tool_calls"] = (nm.get("tool_calls") or []) + calls
                out_msgs.append(nm)
                continue
            if role == "user" and isinstance(content, list) and any(
                    isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
                user_parts = []
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "tool_result":
                        out_msgs.append({"role": "tool", "tool_call_id": b.get("tool_use_id", ""),
                                         "content": _tool_result_content(b.get("content"))})
                    elif b.get("type") == "text":
                        user_parts.append({"type": "text", "text": str(b.get("text") or "")})
                    elif b.get("type") == "image":
                        url = _image_url(b)
                        if url:
                            user_parts.append({"type": "image_url", "image_url": {"url": url}})
                if user_parts:
                    out_msgs.append({"role": "user", "content": _openai_content(user_parts)})
                continue
            nm = dict(m)
            if isinstance(content, list):
                nm["content"] = _openai_content(content)
            out_msgs.append(nm)
        data["messages"] = out_msgs

    # reasoning controls: none/off/minimal or enable_thinking=false -> direct answer mode
    re_eff = data.get("reasoning_effort")
    nested = data.get("reasoning") if isinstance(data.get("reasoning"), dict) else None
    if not re_eff and nested and nested.get("effort") is not None:
        re_eff = nested.get("effort")
    eff_l = re_eff.lower() if isinstance(re_eff, str) else ""
    tpl = data.get("chat_template_kwargs")
    if tpl is None:
        tpl = data.get("template_vars")
    disabled = (
        eff_l in ("none", "off", "disabled", "0", "minimal")
        or data.get("enable_thinking") is False
        or (isinstance(tpl, dict) and tpl.get("enable_thinking") is False)
        or (nested is not None and nested.get("enabled") is False)
    )
    if eff_l in ("none", "off", "disabled", "0", "minimal"):
        data["reasoning_effort"] = "low"
    if isinstance(nested, dict):
        neff = nested.get("effort")
        if isinstance(neff, str) and neff.lower() in ("none", "off", "disabled", "0", "minimal"):
            nested = dict(nested)
            nested["effort"] = "low"
            data["reasoning"] = nested
    if disabled:
        data["reasoning_effort"] = "low"
        if not isinstance(tpl, dict):
            tpl = {}
        tpl = dict(tpl)
        tpl["enable_thinking"] = False
        tpl["no_think"] = True
        data["chat_template_kwargs"] = tpl
    return data


def _is_no_think(data: dict) -> bool:
    tpl = data.get("chat_template_kwargs")
    return isinstance(tpl, dict) and bool(tpl.get("no_think"))


def _translate_logprobs(cps: Any) -> dict | None:
    if not cps:
        return None
    lp_content = []
    for step in cps:
        top = []
        for t in (step.get("top_logprobs") or []):
            item = {"token": t.get("token", ""), "logprob": float(t.get("logprob", 0.0))}
            if t.get("id") is not None:
                item["token_id"] = t.get("id")
            top.append(item)
        s_item = {"token": step.get("token", ""), "logprob": float(step.get("logprob", 0.0)), "top_logprobs": top}
        if step.get("id") is not None:
            s_item["token_id"] = step.get("id")
        lp_content.append(s_item)
    return {"content": lp_content}


def _completion_finish_reason(ev: dict) -> str:
    if ev.get("stopped_limit") or ev.get("stop_type") == "limit":
        return "length"
    if ev.get("stop") or ev.get("stopped_eos") or ev.get("stopped_word"):
        return "stop"
    return "length"


async def _get_session() -> aiohttp.ClientSession:
    global _session
    if _session is None or _session.closed:
        _session = aiohttp.ClientSession()
    return _session


async def _direct_completion(data: dict) -> Response:
    """no_think / enable_thinking=false path: render prompt via /apply-template, run raw
    /completion so the generation starts inside the assistant body (prefilled
    '<|start|>assistant to=user<|message|>'), and translate back to OAI chat.completion
    (JSON or SSE chat.completion.chunk stream) including logprobs."""
    session = await _get_session()
    model_name = data.get("model") or "muse-glimmer-1.5-30b"
    is_stream = bool(data.get("stream"))
    try:
        async with session.post(f"{UPSTREAM}/apply-template", json=data,
                                timeout=aiohttp.ClientTimeout(total=300)) as r:
            if r.status != 200:
                txt = await r.text()
                return Response(txt, status_code=r.status,
                                media_type=r.headers.get("Content-Type", "application/json"))
            rendered = await r.json()
    except Exception as e:
        return Response(json.dumps({"error": {"message": f"upstream unreachable: {e}"}}),
                        status_code=502, media_type="application/json")

    prompt = rendered.get("prompt", "")
    max_tokens = int(data.get("max_tokens") or data.get("max_completion_tokens") or 512)
    n_probs = int(data.get("top_logprobs") or 20) if data.get("logprobs") else 0
    comp = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": float(data.get("temperature", 1.0)),
        "top_p": float(data.get("top_p", 0.95)),
        "top_k": int(data.get("top_k", 64)),
        "min_p": float(data.get("min_p", 0.0)),
        "presence_penalty": float(data.get("presence_penalty", 0.0)),
        "frequency_penalty": float(data.get("frequency_penalty", 0.0)),
        "repeat_penalty": float(data.get("repetition_penalty", 1.0)),
        "stream": is_stream,
    }
    if n_probs > 0:
        comp["n_probs"] = n_probs
    if data.get("stop") is not None:
        comp["stop"] = data["stop"]
    if data.get("seed") is not None:
        comp["seed"] = data["seed"]
    if "cache_prompt" in data:
        comp["cache_prompt"] = data["cache_prompt"]

    if not is_stream:
        try:
            async with session.post(f"{UPSTREAM}/completion", json=comp,
                                    timeout=aiohttp.ClientTimeout(total=7200)) as r:
                txt = await r.text()
                if r.status != 200:
                    return Response(txt, status_code=r.status,
                                    media_type=r.headers.get("Content-Type", "application/json"))
                cr = json.loads(txt)
        except Exception as e:
            return Response(json.dumps({"error": {"message": f"upstream unreachable: {e}"}}),
                            status_code=502, media_type="application/json")
        if isinstance(cr, dict) and cr.get("error") is not None:
            return Response(json.dumps({"error": cr["error"]}, ensure_ascii=False),
                            status_code=502, media_type="application/json")
        content = cr.get("content") or ""
        n_pred = int(cr.get("tokens_predicted") or 0)
        finish = _completion_finish_reason(cr)
        msg = {"role": "assistant", "content": content}
        choice = {"index": 0, "message": msg, "finish_reason": finish}
        if n_probs > 0:
            lp = _translate_logprobs(cr.get("completion_probabilities"))
            if lp is not None:
                choice["logprobs"] = lp
        prompt_tokens = int(cr.get("tokens_evaluated") or 0)
        resp = {
            "id": cr.get("id") or f"chatcmpl-{int(time.time()*1000)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_name,
            "choices": [choice],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": n_pred,
                      "total_tokens": prompt_tokens + n_pred},
        }
        return Response(json.dumps(resp, ensure_ascii=False), media_type="application/json")

    # Streaming SSE path (stream: true + no_think)
    try:
        up = await session.post(f"{UPSTREAM}/completion", json=comp,
                                timeout=aiohttp.ClientTimeout(total=None))
    except Exception as e:
        return Response(json.dumps({"error": {"message": f"upstream unreachable: {e}"}}),
                        status_code=502, media_type="application/json")
    if up.status != 200:
        txt = await up.text()
        ctype = up.headers.get("Content-Type", "application/json")
        up.release()
        return Response(txt, status_code=up.status, media_type=ctype)

    stream_opts = data.get("stream_options")
    include_usage = True
    if isinstance(stream_opts, dict) and stream_opts.get("include_usage") is False:
        include_usage = False

    async def gen():
        cmpl_id = f"chatcmpl-{int(time.time()*1000)}"
        created = int(time.time())
        sent_role = False
        sent_finish = False
        stream_aborted = False
        prompt_tokens = 0
        pred_tokens = 0
        saw_usage = False
        buf = b""

        def _handle_event_line(raw_line: bytes) -> list[bytes]:
            nonlocal cmpl_id, sent_role, sent_finish, stream_aborted, prompt_tokens, pred_tokens, saw_usage
            line = raw_line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                return []
            payload_str = line[5:].strip()
            if not payload_str or payload_str == "[DONE]":
                return []
            try:
                ev = json.loads(payload_str)
            except Exception as e:
                stream_aborted = True
                err = {"error": {"message": f"malformed upstream SSE payload: {e}", "type": "upstream_stream_error"}}
                return [f"data: {json.dumps(err, ensure_ascii=False)}\n\n".encode("utf-8")]
            if isinstance(ev, dict) and ev.get("error") is not None:
                stream_aborted = True
                err = {"error": ev["error"]}
                return [f"data: {json.dumps(err, ensure_ascii=False)}\n\n".encode("utf-8")]
            if ev.get("id"):
                cmpl_id = str(ev["id"])
            if ev.get("tokens_evaluated") is not None:
                prompt_tokens = int(ev["tokens_evaluated"])
                saw_usage = True
            if ev.get("tokens_predicted") is not None:
                pred_tokens = int(ev["tokens_predicted"])
                saw_usage = True
            piece = ev.get("content") or ""
            is_stop = bool(ev.get("stop"))
            lp = _translate_logprobs(ev.get("completion_probabilities")) if n_probs > 0 else None
            out_frames: list[bytes] = []
            if not is_stop:
                if piece or not sent_role:
                    delta: dict[str, Any] = {}
                    if not sent_role:
                        delta["role"] = "assistant"
                        sent_role = True
                    if piece:
                        delta["content"] = piece
                    ch: dict[str, Any] = {"index": 0, "delta": delta, "finish_reason": None}
                    if lp is not None:
                        ch["logprobs"] = lp
                    chunk = {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [ch],
                    }
                    out_frames.append(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                return out_frames

            if piece or not sent_role:
                delta = {}
                if not sent_role:
                    delta["role"] = "assistant"
                    sent_role = True
                if piece:
                    delta["content"] = piece
                ch = {"index": 0, "delta": delta, "finish_reason": None}
                if lp is not None:
                    ch["logprobs"] = lp
                chunk = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [ch],
                }
                out_frames.append(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))

            if not sent_finish:
                finish = _completion_finish_reason(ev)
                fin_ch: dict[str, Any] = {"index": 0, "delta": {}, "finish_reason": finish}
                if lp is not None and not (piece or not sent_role):
                    fin_ch["logprobs"] = lp
                fin_chunk = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [fin_ch],
                }
                out_frames.append(f"data: {json.dumps(fin_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                sent_finish = True

            if include_usage and saw_usage:
                usage_chunk = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": pred_tokens,
                        "total_tokens": prompt_tokens + pred_tokens,
                    },
                }
                out_frames.append(f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
            return out_frames

        try:
            async for raw in up.content.iter_any():
                if not raw:
                    continue
                buf += raw
                while b"\n" in buf:
                    raw_line, buf = buf.split(b"\n", 1)
                    for frame in _handle_event_line(raw_line):
                        yield frame
                    if stream_aborted:
                        break
                if stream_aborted:
                    break
            if not stream_aborted and buf.strip():
                for frame in _handle_event_line(buf):
                    yield frame
            if not stream_aborted:
                if not sent_finish:
                    err_ev = {
                        "error": {
                            "message": "upstream SSE stream ended without completion (missing stop event)",
                            "type": "upstream_stream_truncated",
                        }
                    }
                    yield f"data: {json.dumps(err_ev, ensure_ascii=False)}\n\n".encode("utf-8")
                else:
                    yield b"data: [DONE]\n\n"
        except Exception as e:
            err_ev = {"error": {"message": f"upstream SSE read error: {e}", "type": "upstream_stream_error"}}
            yield f"data: {json.dumps(err_ev, ensure_ascii=False)}\n\n".encode("utf-8")
        finally:
            up.release()

    return StreamingResponse(gen(), status_code=200, media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})


@app.on_event("startup")
async def _startup():
    await _get_session()


@app.on_event("shutdown")
async def _shutdown():
    global _session
    if _session is not None and not _session.closed:
        await _session.close()
    _session = None


def _headers(request: Request) -> dict:
    out = {}
    for k, v in request.headers.items():
        if k.lower() in ("host", "content-length", "accept-encoding", "connection", "transfer-encoding"):
            continue
        out[k] = v
    return out


def _response_headers(up: aiohttp.ClientResponse) -> dict:
    out = {}
    for k, v in up.headers.items():
        if k.lower() in ("content-length", "transfer-encoding", "connection", "content-encoding"):
            continue
        out[k] = v
    return out


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD"])
async def proxy(path: str, request: Request):
    body = await request.body()
    if request.method == "POST" and path.rstrip("/") == "v1/chat/completions" and body:
        try:
            obj = json.loads(body)
            nobj = normalize(obj)
        except Exception as e:
            return Response(json.dumps({"error": {"message": f"compat-proxy normalize error: {e}"}}),
                            status_code=400, media_type="application/json")
        if _is_no_think(nobj):
            return await _direct_completion(nobj)
        body = json.dumps(nobj, ensure_ascii=False).encode("utf-8")
    url = f"{UPSTREAM}/{path}"
    if request.url.query:
        url += "?" + request.url.query
    hdrs = _headers(request)
    session = await _get_session()
    try:
        up = await session.request(request.method, url, data=body if body else None,
                                   headers=hdrs, allow_redirects=False, timeout=aiohttp.ClientTimeout(total=None))
    except Exception as e:
        return Response(json.dumps({"error": {"message": f"upstream unreachable: {e}"}}),
                        status_code=502, media_type="application/json")
    ctype = up.headers.get("Content-Type", "application/octet-stream")
    if "text/event-stream" in ctype:
        async def gen():
            try:
                async for chunk in up.content.iter_any():
                    if chunk:
                        yield chunk
            finally:
                up.release()
        return StreamingResponse(gen(), status_code=up.status, media_type=ctype,
                                 headers=_response_headers(up))
    data = await up.read()
    up.release()
    return Response(data, status_code=up.status, media_type=ctype, headers=_response_headers(up))


def main():
    global UPSTREAM
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default=UPSTREAM)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18020)
    args = ap.parse_args()
    UPSTREAM = args.upstream.rstrip("/")
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
