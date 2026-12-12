import OpenAI from "openai";

const client = new OpenAI({
  baseURL: (process.env.CLLM_URL ?? "http://127.0.0.1:8080") + "/v1",
  apiKey: process.env.CLLM_API_KEY ?? "sk-cllm-local",
  timeout: 1_800_000,
});

const stream = await client.chat.completions.create({
  model: process.env.CLLM_MODEL ?? "cllm",
  messages: [{ role: "user", content: "What is 6 times 7?" }],
  max_tokens: 128,
  stream: true,
});

for await (const chunk of stream) {
  process.stdout.write(chunk.choices[0]?.delta.content ?? "");
}

process.stdout.write("\n");
