import argparse
import os
import sys
import time
from contextlib import ExitStack

from openai import APIConnectionError, APIError, APIStatusError, OpenAI
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from benchmark import COLIBRI_URL, PROJECT, colibri


def available_model(client, process=None):
    deadline = time.monotonic() + float(os.environ.get("STARTUP_TIMEOUT", "300"))
    while True:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"Colibri завершился с кодом {process.returncode}.")
        try:
            models = client.with_options(timeout=5).models.list().data
        except APIConnectionError:
            if process is None or time.monotonic() >= deadline:
                raise
            time.sleep(0.5)
        else:
            if not models:
                raise RuntimeError("API доступен, но список моделей пуст.")
            return models[0].id


def error_message(error):
    if isinstance(error, APIConnectionError):
        return "Не удалось связаться с Colibri. Проверь адрес API и состояние сервера."
    if isinstance(error, APIStatusError):
        return f"Colibri вернул HTTP {error.status_code}: {error.message}"
    return str(error)


def chat(client, model, tracer):
    messages = []
    print("Введи сообщение. Для выхода используй /exit.")
    while True:
        try:
            question = input("Ты: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if question == "/exit":
            return
        if not question:
            continue

        user_message = {"role": "user", "content": question}
        try:
            with tracer.start_as_current_span(
                "colibri.chat turn",
                attributes={
                    "openinference.span.kind": "LLM",
                    "llm.model_name": model,
                    "input.value": question,
                    "chat.turn": len(messages) // 2 + 1,
                    "chat.history_messages": len(messages),
                },
            ) as span:
                reply = client.chat.completions.create(
                    model=model,
                    messages=[*messages, user_message],
                    max_tokens=128,
                    temperature=0,
                    extra_body={"enable_thinking": False},
                )
                answer = reply.choices[0].message.content if reply.choices else None
                if not answer or not answer.strip():
                    raise ValueError("Colibri вернул пустой ответ.")
                span.set_attribute("output.value", answer)
                if reply.usage is not None:
                    span.set_attribute("llm.token_count.prompt", reply.usage.prompt_tokens)
                    span.set_attribute("llm.token_count.completion", reply.usage.completion_tokens)
        except (APIError, ValueError) as error:
            print(error_message(error), file=sys.stderr)
            continue
        messages.extend((user_message, {"role": "assistant", "content": answer}))
        print(f"Модель: {answer}")


def main():
    parser = argparse.ArgumentParser(description="Терминальный чат с локальной моделью Colibri")
    parser.add_argument("--base-url", default=f"{COLIBRI_URL}/v1", help="базовый адрес API")
    parser.add_argument("--check", action="store_true", help="проверить API и вывести модель")
    parser.add_argument("--serve", action="store_true", help="запустить Colibri из Docker-образа")
    args = parser.parse_args()
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")

    try:
        with ExitStack() as stack:
            process = None
            if args.serve:
                print("Запускаю Colibri…", file=sys.stderr)
                process = stack.enter_context(colibri(int(os.environ.get("BENCHMARK_CONTEXT_LENGTH", "4096"))))
            client = stack.enter_context(OpenAI(
                base_url=args.base_url,
                api_key=os.environ.get("OPENAI_API_KEY") or "local",
                timeout=float(os.environ.get("REQUEST_TIMEOUT", "300")),
                max_retries=0,
            ))
            model = available_model(client, process)
            print(f"API доступен (GET /v1/models) · {args.base_url} · {model}")
            if args.check:
                return 0

            tracer = trace.get_tracer(__name__)
            if endpoint:
                provider = TracerProvider(resource=Resource.create({
                    "service.name": "colibri-chat",
                    "openinference.project.name": PROJECT,
                }))
                provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
                stack.callback(provider.shutdown)
                tracer = provider.get_tracer(__name__)
            with tracer.start_as_current_span(
                "task-3 chat session", attributes={"openinference.span.kind": "CHAIN"},
            ):
                chat(client, model, tracer)
    except (APIError, OSError, RuntimeError, ValueError) as error:
        print(error_message(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
