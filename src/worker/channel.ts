import { createCipheriv, createDecipheriv, createHmac, randomBytes } from "node:crypto";

// Both endpoints use the same per-launch channel. No reusable rendezvous secret is copied to the notebook.
export const channelKey = (secret: string, launch: string) =>
  createHmac("sha256", secret).update(launch).digest("hex");

export const topic = (secret: string) => "cllm-" + channelKey(secret, "status").slice(0, 40);

export function seal(secret: string, message: string) {
  const iv = randomBytes(12);
  const cipher = createCipheriv("aes-256-gcm", Buffer.from(secret, "hex"), iv);

  return Buffer.concat([iv, cipher.update(message), cipher.final(), cipher.getAuthTag()]).toString(
    "base64url",
  );
}

export function unseal(secret: string, message: string) {
  const raw = Buffer.from(message, "base64url");

  if (raw.length < 28) {
    return;
  }

  try {
    const decipher = createDecipheriv(
      "aes-256-gcm",
      Buffer.from(secret, "hex"),
      raw.subarray(0, 12),
    );

    decipher.setAuthTag(raw.subarray(-16));

    return Buffer.concat([decipher.update(raw.subarray(12, -16)), decipher.final()]).toString(
      "utf8",
    );
  } catch {
    return undefined;
  }
}
