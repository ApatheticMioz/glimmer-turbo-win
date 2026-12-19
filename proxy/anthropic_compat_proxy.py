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


def normalize(data: dict) -> dict:
    data = dict(data)
    # top-level Seppia/llama.cpp system field
    system = data.get("system")
    if isinstance(system, str) and system.strip():
        msgs = list(data.get("messages") or [])
        if not msgs or not isinstance(msgs[0], dict) or msgs[0].get("role") != "system":
            msgs.insert(0, {"role": "system", "content": system})
        data["messages"] = msgs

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
                texts, calls = [], []
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "tool_use":
                        calls.append({
                            "id": b.get("id") or f"call_{len(calls)}",
                            "type": "function",
                            "function": {"name": b.get("name", ""),
                                         "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False)},
                        })
                    elif b.get("type") in (None, "text"):
                        texts.append(str(b.get("text") or b.get("content") or ""))
                nm = dict(m)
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


async def _direct_completion(data: dict) -> Response:
    """no_think / enable_thinking=false path: render prompt via /apply-template, run raw
    /completion so the generation starts inside the assistant body (prefilled
    '<|start|>assistant to=user<|message|>'), and translate back to OAI chat.completion
    including logprobs.content[0].top_logprobs."""
    assert _session is not None
    model_name = data.get("model") or "muse-glimmer-1.5-30b"
    async with _session.post(f"{UPSTREAM}/apply-template", json=data,
                             timeout=aiohttp.ClientTimeout(total=300)) as r:
        if r.status != 200:
            txt = await r.text()
            return Response(txt, status_code=r.status, media_type="application/json")
        rendered = await r.json()
    prompt = rendered.get("prompt", "")
    max_tokens = int(data.get("max_tokens") or 512)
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
        "stream": False,
    }
    if n_probs > 0:
        comp["n_probs"] = n_probs
    if data.get("stop") is not None:
        comp["stop"] = data["stop"]
    if data.get("seed") is not None:
        comp["seed"] = data["seed"]
    async with _session.post(f"{UPSTREAM}/completion", json=comp,
                             timeout=aiohttp.ClientTimeout(total=7200)) as r:
        txt = await r.text()
        if r.status != 200:
            return Response(txt, status_code=r.status, media_type="application/json")
        cr = json.loads(txt)
    content = cr.get("content") or ""
    n_pred = int(cr.get("tokens_predicted") or 0)
    finish = "stop" if cr.get("stop") else "length"
    msg = {"role": "assistant", "content": content}
    choice = {"index": 0, "message": msg, "finish_reason": finish}
    if n_probs > 0:
        cps = cr.get("completion_probabilities") or []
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
        choice["logprobs"] = {"content": lp_content}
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


@app.on_event("startup")
async def _startup():
    global _session
    _session = aiohttp.ClientSession()


@app.on_event("shutdown")
async def _shutdown():
    global _session
    if _session is not None:
        await _session.close()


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
            if _is_no_think(nobj):
                return await _direct_completion(nobj)
            body = json.dumps(nobj, ensure_ascii=False).encode("utf-8")
        except Exception as e:
            return Response(json.dumps({"error": {"message": f"compat-proxy normalize error: {e}"}}),
                            status_code=400, media_type="application/json")
    url = f"{UPSTREAM}/{path}"
    if request.url.query:
        url += "?" + request.url.query
    hdrs = _headers(request)
    assert _session is not None
    try:
        up = await _session.request(request.method, url, data=body if body else None,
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
