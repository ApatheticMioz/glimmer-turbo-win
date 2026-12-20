import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "proxy"))

from anthropic_compat_proxy import normalize  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
