import { Schema as S } from "effect";

const text = S.optionalKey(S.String);
const number = S.optionalKey(S.Finite);
const bool = S.optionalKey(S.Boolean);
const list = S.optionalKey(S.Array(S.String));
const positive = S.Int.check(S.isGreaterThan(0));
export const Provider = S.Literals(["colab", "kaggle"]);

const Kind = S.Literals(["chat", "image", "video"]);
const args = S.optionalKey(S.Array(S.Union([S.String, S.Finite])));

export const Entry = S.Struct({
  hf: text,
  alias_of: text,
  provider: S.optionalKey(Provider),
  runtime: text,
  kind: S.optionalKey(Kind),
  quant: text,
  file: text,
  ctx: S.optionalKey(positive),
  compact_reserve: S.optionalKey(positive),
  vram_gb: number,
  active_b: number,
  desc: text,
  tags: list,
  args,
  template: text,
  mmproj: text,
  mmproj_repo: text,
  image_max_tokens: number,
  pipeline: text,
  opts: S.optionalKey(S.JsonObject),
  setup: text,
  start: text,
  start_timeout: number,
  llamacpp_build: text,
  llamacpp_ref: text,
  llamacpp_repo: text,
  prefer_cached_binary: bool,
  stages: number,
  layers_per_stage: S.optionalKey(S.Array(S.Finite)),
  total_layers: number,
  hidden_dim: number,
  num_heads: number,
  num_kv_heads: number,
  head_dim: number,
  num_experts: number,
  vocab_size: number,
  dataset: text,
  spec_k: number,
  draft_model: text,
  draft_file: text,
  draft_hf: text,
  draft_quant: text,
  draft_ngld: number,
  draft_args: args,
});

export type Entry = typeof Entry.Type;

export const Model = S.Struct({
  ...Entry.fields,
  key: S.String,
  target: S.String,
  hf: S.String,
  ctx: positive,
  runtime: S.String,
  kind: Kind,
  engine: text,
});

export type Model = typeof Model.Type;

export const Job = S.Struct({
  ...Model.fields,
  account: S.String,
  api_key: S.String,
  session_seconds: S.Finite,
  workdir: S.String,
  build_only: S.Boolean,
  llamacpp_build: S.String,
  llamacpp_repo: S.String,
  llamacpp_ref: S.String,
  extra_server_args: S.Array(S.String),
  chat_template: S.NullOr(S.String),
  ntfy_server: S.String,
  rendezvous_secret: S.String,
  gist_id: text,
  gist_token: S.String,
  hf_token: S.String,
  model_hf: S.String,
  model_key: S.String,
  hub_url: text,
  hub_key: text,
  stage_idx: S.Finite,
});

export type Job = typeof Job.Type;
