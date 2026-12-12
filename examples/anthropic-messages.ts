import Anthropic from "@anthropic-ai/sdk";

const client = new Anthropic({
  baseURL: process.env.CLLM_URL ?? "http://127.0.0.1:8080",
  apiKey: process.env.CLLM_API_KEY ?? "sk-cllm-local",
  timeout: 1_800_000,
});

const stream = await client.messages.create({
  model: process.env.CLLM_MODEL ?? "cllm",
  messages: [{ role: "user", content: "What is 6 times 7?" }],
  max_tokens: 128,
  stream: true,
});

for await (const event of stream) {
  if (event.type === "content_block_delta" && event.delta.type === "text_delta") {
    process.stdout.write(event.delta.text);
  }
}

process.stdout.write("\n");
