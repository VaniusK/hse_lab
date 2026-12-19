"""Печать протокола измерений второй работы в Markdown."""

import json
import statistics
import sys
from pathlib import Path

METRICS = ("input_tokens", "output_tokens", "ttft", "output_speed", "run_seconds")
HEADER = "input_tokens | output_tokens | ttft (с) | output_speed (токенов/с) | run_seconds (с)"


def numbers(rows):
    for name in METRICS:
        values = [r[name] for r in rows if r.get(name) is not None]
        yield f"{statistics.mean(values):.3f}".rstrip("0").rstrip(".") if values else "н/д"


def table(headers, values):
    print("|", headers, "|")
    print("|" + "---|" * len(values))
    print("|", " | ".join(values), "|\n")


def series(rows):
    mode = rows[0]["mode"]
    print(f'### {rows[0]["model"]} · {mode}\n')
    for i, row in enumerate(rows, 1):
        print(f"**Запрос {i}**\n\n```text\n{row['prompt']}\n```\n")
        print(f"Ожидаемое решение — «{row['expected']}».\n")
        if "error" in row:
            print("Ошибка —", row["error"], "\n")
        if "answer" in row:
            print(f"```text\n{row['answer']}\n```\n")
        values = ["да" if row[k] else "нет" for k in ("valid", "correct")]
        table("Способ | Структура | Решение | " + HEADER, [mode, *values, *numbers([row])])
    rates = [f"{statistics.mean(r[k] for r in rows):.0%}" for k in ("valid", "correct")]
    print("**Итоги серии**\n")
    table("Структура | Решение | " + HEADER, [*rates, *numbers(rows)])


def main(directory):
    def read(name, size):
        rows = list(map(json.loads, (directory / name).read_text().splitlines()))
        if len(rows) != size:
            raise ValueError(f"{name} содержит {len(rows)} из {size} запросов")
        return rows

    cloud = read("cloud.jsonl", 13)
    local = read("local.jsonl", 5)
    print("## Задание 1. Память сессии\n")
    for row in cloud[:3]:
        print(f"**{row['mode']}**. {row['prompt']}\n\n> {row.get('answer') or row.get('error')}\n")
    print("## Задание 2. Облачная модель\n")
    series(cloud[3:8])
    series(cloud[8:])
    print("## Задание 3. Прогретая локальная модель\n")
    series(local)


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "output"))
