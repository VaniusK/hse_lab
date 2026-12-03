import io
import json
import unittest
from unittest.mock import patch

import httpx
from openai import OpenAI
from opentelemetry import trace

from chat import available_model, chat


class ChatTest(unittest.TestCase):
    def test_chat_sends_history_and_keeps_failed_turn_out_of_it(self):
        requests = []

        def handle(request):
            requests.append(json.loads(request.content)["messages"])
            if len(requests) == 2:
                return httpx.Response(503, json={"error": {"message": "Сервер занят"}})
            answer = "Запомнил." if len(requests) == 1 else "Маяк-17."
            return httpx.Response(200, json={
                "id": "test-completion",
                "object": "chat.completion",
                "created": 0,
                "model": "test-model",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": answer}}],
            })

        first = {"role": "user", "content": "Код проекта Маяк-17"}
        with (
            OpenAI(base_url="http://colibri/v1", api_key="local", max_retries=0,
                   http_client=httpx.Client(transport=httpx.MockTransport(handle))) as client,
            patch("builtins.input", side_effect=[first["content"], "Сбой", "Какой код?", "/exit"]),
            patch("sys.stdout", new_callable=io.StringIO) as stdout,
            patch("sys.stderr", new_callable=io.StringIO) as stderr,
        ):
            chat(client, "test-model", trace.get_tracer("test"))

        self.assertIn("HTTP 503", stderr.getvalue())
        self.assertIn("Модель: Маяк-17.", stdout.getvalue())
        self.assertEqual(requests[0], [first])
        self.assertEqual(requests[2], [
            first,
            {"role": "assistant", "content": "Запомнил."},
            {"role": "user", "content": "Какой код?"},
        ])

    def test_available_model_uses_openai_models_endpoint(self):
        def handle(request):
            self.assertEqual(request.url.path, "/v1/models")
            return httpx.Response(200, json={
                "object": "list",
                "data": [{"id": "test-model", "object": "model",
                          "created": 0, "owned_by": "colibri"}],
            })

        with OpenAI(base_url="http://colibri/v1", api_key="local",
                    http_client=httpx.Client(transport=httpx.MockTransport(handle))) as client:
            self.assertEqual(available_model(client), "test-model")
