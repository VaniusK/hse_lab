import { Codex } from "@openai/codex-sdk";
import { createInterface } from "node:readline";
import { mkdtempSync } from "node:fs";

const codex = new Codex();
const workingDirectory = mkdtempSync("/tmp/task-");
const model = process.env.CLOUD_MODEL;
let thread;
for await (const line of createInterface({ input: process.stdin })) {
  const { prompt, schema, follow } = JSON.parse(line);
  if (!follow) {
    thread = codex.startThread({
      model, workingDirectory, skipGitRepoCheck: true, sandboxMode: "read-only",
      approvalPolicy: "never", modelReasoningEffort: "low",
    });
  }
  const start = performance.now();
  const result = {};
  try {
    const { events } = await thread.runStreamed(prompt, {
      outputSchema: schema, signal: AbortSignal.timeout(180000),
    });
    for await (const event of events) {
      if (event.type === "turn.failed") throw Error(event.error.message);
      if (event.type === "error") throw Error(event.message);
      if (event.type === "item.completed" && event.item.type === "agent_message") {
        result.answer = event.item.text;
      }
      if (event.type === "turn.completed") {
        result.input_tokens = event.usage.input_tokens;
        result.output_tokens = event.usage.output_tokens;
      }
    }
    if (!result.answer) throw Error("Нет сообщения модели");
  } catch (error) {
    result.error = error.message.slice(0, 350);
  }
  result.run_seconds = (performance.now() - start) / 1000;
  console.log(JSON.stringify(result));
}
