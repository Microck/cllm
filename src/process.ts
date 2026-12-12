import { Effect, Stream } from "effect";
import { ChildProcess, ChildProcessSpawner } from "effect/process";
import { problem } from "./config.js";

interface Command {
  bin: string;
  args: ReadonlyArray<string>;
  options?: ChildProcess.CommandOptions;
}

export const start = Effect.fn("process.start")(function* ({ bin, args, options }: Command) {
  const spawner = yield* ChildProcessSpawner.ChildProcessSpawner;

  return yield* spawner
    .spawn(ChildProcess.make(bin, [...args], { stdin: "ignore", extendEnv: true, ...options }))
    .pipe(
      Effect.mapError(() =>
        problem(
          `Cannot start ${bin}. Check that it is installed and on PATH.`,
          503,
          "command_unavailable",
        ),
      ),
    );
});

// Drain both pipes even when a caller needs only a bounded diagnostic excerpt.
function capture<E>(stream: Stream.Stream<Uint8Array, E>, keep?: number) {
  const text = Stream.decodeText(stream);

  if (!keep) {
    return Stream.mkString(text);
  }

  return Stream.runFold(
    text,
    () => "",
    (out, part) => (keep > 0 ? (out + part).slice(0, keep) : (out + part).slice(keep)),
  );
}

export const run = Effect.fn("process.run")(function* ({
  keep,
  ...command
}: Command & { keep?: number }) {
  const child = yield* start(command);

  return yield* Effect.all(
    {
      code: child.exitCode,
      stdout: capture(child.stdout, keep),
      stderr: capture(child.stderr, keep),
    },
    { concurrency: 3 },
  );
}, Effect.scoped);

export const checked = Effect.fn("process.checked")(function* (command: Command) {
  const result = yield* run(command);

  if (result.code !== 0) {
    return yield* problem(
      `${command.bin} exited with status ${result.code}`,
      502,
      "command_failed",
    );
  }

  return result.stdout.trim();
});
