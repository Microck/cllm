import { Effect } from "effect";
import { array, object, string, type Json } from "./protocol.js";
import { problem } from "./config.js";

// Text engines get only measurements from embedded images. Never fetch client-supplied URLs.
const describe = Effect.fn("vision.describe")(function* (part: Json, index: number) {
  const uri = string(object(part.image_url).url ?? part.image_url);

  const encoded =
    string(object(part.source).data ?? part.data) ||
    uri.match(/^data:image\/[\w.+-]+;base64,(.+)$/s)?.[1];

  if (!encoded) return { type: "text", text: "[Remote image unavailable to this text model]" };

  if (encoded.length > 32 * 1024 * 1024)
    return yield* problem("Embedded image exceeds 24 MiB.", 413);

  return yield* Effect.tryPromise({
    try: async () => {
      const { default: sharp } = await import("sharp");
      const image = sharp(Buffer.from(encoded, "base64"), { limitInputPixels: 40000000 });
      const { width, height, format } = await image.metadata();

      const small = await image
        .resize(96, 96, { fit: "fill" })
        .removeAlpha()
        .toColourspace("srgb")
        .png()
        .toBuffer();

      const { dominant, entropy } = await sharp(small).stats();
      const text = `[Image ${index} measurements only. ${format}, ${width}×${height} px, dominant RGB (${dominant.r}, ${dominant.g}, ${dominant.b}), entropy ${entropy.toFixed(2)}. The model cannot see the pixels or read text in the image.]`;

      return { type: "text", text };
    },
    catch: () => problem("Could not decode the attached image."),
  });
});

export const adaptImages = Effect.fn("vision.adapt")(function* (payload: Json) {
  let index = 0;

  if (!Array.isArray(payload.messages)) return payload;

  const messages = yield* Effect.forEach(array(payload.messages), (entry) =>
    Effect.gen(function* () {
      const message = object(entry);

      if (!Array.isArray(message.content)) return entry;

      const content = yield* Effect.forEach(array(message.content), (part) => {
        const block = object(part);

        if (!["image", "image_url", "input_image"].includes(string(block.type)))
          return Effect.succeed(part);

        return describe(block, ++index);
      });

      return { ...message, content };
    }),
  );

  return index ? { ...payload, messages } : payload;
});
