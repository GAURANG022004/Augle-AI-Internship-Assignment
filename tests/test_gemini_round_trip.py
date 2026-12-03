
"""Offline regression. The HTTP transport is mocked, not the SDK serializer."""
import base64
import json
import unittest

import httpx
from google import genai
from google.genai import types

from llm_auditor import GeminiBackend, TOOL_SPECS


class GeminiRoundTripTest(unittest.TestCase):
    def test_signature_ids_and_tool_result_survive_the_sdk_wire_round_trip(self):
        signature = base64.b64encode(b"opaque-regression-signature").decode()
        cases = [("find_small_boxes", {"top_n": 3}), ("class_distribution", {})]
        for name, arguments in cases:
            with self.subTest(tool=name):
                requests = []
                call_id = f"test-{name}"
                function_call = {"id": call_id, "name": name, "args": arguments}
                model_parts = [
                    {"text": "Preparing audit."},
                    {"functionCall": function_call, "thoughtSignature": signature},
                ]

                def transport(request):
                    requests.append(json.loads(request.content))
                    if len(requests) == 1:
                        parts = model_parts
                    else:
                        wire = requests[-1]["contents"]
                        self.assertEqual([turn["role"] for turn in wire], ["user", "model", "user"])
                        self.assertEqual(wire[1]["parts"], model_parts)
                        self.assertEqual(wire[2]["parts"], [{"functionResponse": {
                            "name": name, "id": call_id, "response": {"output": {"count": 7}},
                        }}])
                        parts = [{"text": "Fixture answer based on count 7."}]
                    return httpx.Response(200, json={"candidates": [{
                        "content": {"role": "model", "parts": parts},
                        "finishReason": "STOP",
                    }]})

                with httpx.Client(transport=httpx.MockTransport(transport)) as http:
                    client = genai.Client(
                        vertexai=False,
                        api_key="offline-placeholder",
                        http_options=types.HttpOptions(api_version="v1beta", httpx_client=http),
                    )
                    backend = GeminiBackend(client=client)
                    backend.demo_tool = name
                    messages = [{"role": "user", "content": "Audit the data."}]
                    first = backend.complete("Use the audit tool.", messages, TOOL_SPECS)
                    self.assertEqual(len(first.tool_calls), 1)
                    call = first.tool_calls[0]
                    self.assertEqual((call.id, call.name, call.arguments), (call_id, name, arguments))
                    replay = backend.assistant_message(first)
                    self.assertIs(replay, first.model_content)
                    messages.append(replay)
                    messages.extend(backend.tool_result_messages([(call, '{"count": 7}')]))
                    final = backend.complete("Use the audit tool.", messages, TOOL_SPECS)
                    self.assertIn("count 7", final.text)
                    self.assertEqual(final.tool_calls, [])
                    self.assertEqual(len(requests), 2)
                    modes = [r["toolConfig"]["functionCallingConfig"]["mode"] for r in requests]
                    self.assertEqual(modes, ["ANY", "NONE"])


if __name__ == "__main__":
    unittest.main()
