#!/usr/bin/env node
import { appendFileSync, readFileSync } from "node:fs";
import { join } from "node:path";
import assert from "node:assert/strict";

const root = process.env.CLLM_ROOT;
const [group, action, ...args] = process.argv.slice(2);

assert.equal(group, "kernels");

assert.equal(process.env.KAGGLE_API_TOKEN, "KGAT_fixture");

assert.ok(!process.env.KAGGLE_KEY);

const ref = "fixture/cllm-build-cache";

switch (action) {
  case "push": {
    assert.equal(args[0], "-p");
    const metadata = JSON.parse(readFileSync(join(args[1], "kernel-metadata.json"), "utf8"));
    assert.equal(metadata.id, ref);
    assert.equal(metadata.is_private, true);
    break;
  }

  case "status":
    assert.deepEqual(args, [ref]);
    process.stdout.write(`${ref} has status "KernelWorkerStatus.ERROR"\n`);
    break;
  case "delete":
    assert.deepEqual(args, [ref, "-y"]);
    break;
  default:
    throw new Error("Unexpected provider operation");
}

appendFileSync(join(root, "actions"), action + " " + ref + "\n");
