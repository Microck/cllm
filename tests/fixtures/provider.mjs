#!/usr/bin/env node
import { appendFileSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { gunzipSync } from "node:zlib";
import assert from "node:assert/strict";

const root = process.env.CLLM_ROOT;
const [auth, method, command, flag, name, ...args] = process.argv.slice(2);

assert.equal(auth, "--auth");

assert.equal(method, "oauth2");

assert.equal(flag, "-s");

assert.match(name, /^cllm-fixture-[0-9a-f]{8}$/);

const actions = join(root, "actions");
const firstCall = !existsSync(actions);

appendFileSync(actions, command + " " + name + "\n");

switch (command) {
  case "new":
    assert.deepEqual(args, ["--gpu", "T4"]);

    // Colab often has no GPU free on the first try, so refuse once to exercise the retry.
    if (firstCall) {
      console.error("Service unavailable");
      process.exit(1);
    }

    break;
  case "ssh": {
    assert.deepEqual(args.slice(2), ["--", "python3", "-u", "-"]);
    const source = readFileSync(0, "utf8");
    const encoded = source.match(/b64decode\("([a-zA-Z0-9+/=]+)"\)\)\)/)[1];
    const { job } = JSON.parse(gunzipSync(Buffer.from(encoded, "base64")));
    assert.equal(job.key, "validate-3b");
    assert.equal(job.account, "fixture");
    writeFileSync(join(root, "channel"), job.rendezvous_secret);
    setInterval(() => {}, 10_000);
    break;
  }

  case "stop":
    break;
  default:
    throw Error(command);
}
