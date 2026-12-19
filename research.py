import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Literal

import httpx
from opentelemetry.trace import StatusCode as OTELStatus
from pydantic import BaseModel, ConfigDict, ValidationError

from benchmark import (COLIBRI_URL, BatchSpanProcessor, OTLPSpanExporter, Resource,
                       TracerProvider, colibri, measure, wait_for_http)


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    shortAnswer: Literal["да", "нет"]
    description: str


RULES = ("Сравни две фразы о заказе. Одинаков ли их смысл? Ответ «да» только если "
         "из каждой фразы следует другая. При неоднозначности или нехватке данных "
         "отвечай «нет». Дай краткое объяснение по-русски до 8 слов.")
FORMAT = (' Верни только JSON с двумя строковыми полями: shortAnswer («да» или «нет») '
          'и description (объяснение).')
CASES = [
    ("Заказ весит 1 кг. | Вес заказа 1000 г.", "да"),
    ("Заказ оплачен. | Заказ не оплачен.", "нет"),
    ("Доставка бесплатная. | За доставку платить не нужно.", "да"),
    ("В заказе ровно три книги. | В заказе ровно пять книг.", "нет"),
    ("Заказ доставят скоро. | Заказ доставят завтра.", "нет"),
]
OUT = Path("/output")


def score(text, expected):
    try:
        answer = Answer.model_validate_json(text)
    except ValidationError:
        return dict(valid=False, correct=False)
    return dict(valid=True, correct=answer.shortAnswer == expected)


def save(file, span, row):
    if row.get("expected"):
        row.update(score(row.get("answer", ""), row["expected"]))
    row["trace_id"] = f"{span.get_span_context().trace_id:032x}"
    span.set_attributes({"openinference.span.kind": "LLM", "llm.model_name": row["model"],
                         "input.value": row["prompt"], "output.value": row.get("answer", "")})
    for key, value in row.items():
        if value is not None and key not in ("prompt", "answer"):
            span.set_attribute(key, value)
    if "error" in row:
        span.set_status(OTELStatus.ERROR, row["error"])
    line = json.dumps(row, ensure_ascii=False)
    print(line, flush=True)
    print(line, file=file, flush=True)


def local(client, tracer):
    with colibri(4096) as process:
        model = wait_for_http(client, COLIBRI_URL + "/v1/models", 300, process).json()["data"][0]["id"]
        with tracer.start_as_current_span("warmup") as span:
            measure(client, model, "Ответь одним словом: привет", 8, span)
        with (OUT / "local.jsonl").open("w") as file:
            for case, expected in CASES:
                prompt = RULES + FORMAT + "\n" + case
                row = dict(model=model, mode="CPU", prompt=prompt, expected=expected)
                with tracer.start_as_current_span("Qwen CPU") as span:
                    try:
                        row.update(measure(client, model, prompt, 128, span))
                    except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                        row["error"] = str(exc)
                    save(file, span, row)


def queries():
    second = "Какой код я просил запомнить? Если кода в диалоге нет, ответь «неизвестно»."
    yield "Диалог", "Запомни код заказа РИФ-739. Ответь «принято».", None
    yield "Продолжение", second, None
    yield "Новая сессия", second, None
    for mode in ("Промпт", "JSON Schema"):
        for case, expected in CASES:
            yield mode, RULES + (FORMAT if mode == "Промпт" else "") + "\n" + case, expected


def cloud(tracer):
    with subprocess.Popen(["node", "cloud.mjs"], text=True, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as sdk, (OUT / "cloud.jsonl").open("w") as file:
        for mode, prompt, expected in queries():
            request = dict(prompt=prompt, follow=mode == "Продолжение")
            if mode == "JSON Schema":
                request["schema"] = Answer.model_json_schema()
            with tracer.start_as_current_span(mode) as span:
                print(json.dumps(request), file=sdk.stdin, flush=True)
                line = sdk.stdout.readline()
                if not line:
                    raise RuntimeError("Процесс Codex SDK завершился без ответа")
                row = dict(model=os.environ["CLOUD_MODEL"], mode=mode, prompt=prompt,
                           expected=expected, **json.loads(line))
                save(file, span, row)


def main():
    endpoint = os.environ["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"]
    provider = TracerProvider(resource=Resource.create({"openinference.project.name": "hse-part2"}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    try:
        with httpx.Client(timeout=600) as client:
            wait_for_http(client, endpoint.removesuffix("/v1/traces") + "/healthz", 90)
            tracer = provider.get_tracer(__name__)
            if sys.argv[1:] == ["cloud"]:
                cloud(tracer)
            else:
                local(client, tracer)
    finally:
        provider.shutdown()


if __name__ == "__main__":
    main()
