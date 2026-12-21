import { describe, expect, it } from "vitest";
import {
  AGENT_PROBE_EMPTY,
  AGENT_PROBE_KEY_REQUIRED,
  AGENT_PROBE_NOT_REACHED,
  AGENT_PROBE_NO_ENDPOINT,
  AGENT_PROBE_REACHED,
  HostSession,
  probeGalleryAgent,
} from "../src/core/index.js";

describe("agent provider reachability", () => {
  it("reports a preset model list as reached and does not return the key", async () => {
    let called = "";
    const result = await probeGalleryAgent({
      kind: "grok",
      url: "https://api.x.ai/v1/chat/completions",
      apiKey: "xai-secret",
      fetchImpl: async (url, init) => {
        called = url;
        expect(init?.method).toBe("GET");
        expect(init?.headers?.Authorization).toBe("Bearer xai-secret");
        return {
          ok: true,
          status: 200,
          text: async () => JSON.stringify({ models: [{ id: "grok-4.7" }] }),
        };
      },
    });
    expect(called).toBe("https://api.x.ai/v1/language-models");
    expect(result).toMatchObject({ reached: true, ok: true, status: 200, message: AGENT_PROBE_REACHED });
    expect(JSON.stringify(result)).not.toContain("xai-secret");
  });

  it("says the API answered when the provider returns an error status", async () => {
    const result = await probeGalleryAgent({
      kind: "grok",
      apiKey: "xai-secret",
      fetchImpl: async () => ({
        ok: false,
        status: 500,
        text: async () => JSON.stringify({ error: { message: "unavailable" } }),
      }),
    });
    expect(result.reached).toBe(true);
    expect(result.ok).toBe(false);
    expect(result.status).toBe(500);
    expect(result.message).toBe(
      "The API answered with HTTP 500 at https://api.x.ai/v1/language-models: unavailable",
    );
    expect(result.message).toContain("https://api.x.ai/v1/language-models");
    expect(result.message).not.toContain("xai-secret");
  });

  it("keeps the network error and the address when the request fails", async () => {
    const result = await probeGalleryAgent({
      kind: "grok",
      apiKey: "xai-secret",
      fetchImpl: async () => {
        throw new TypeError("Failed to fetch");
      },
    });
    expect(result.reached).toBe(false);
    expect(result.message).toBe(
      "Not reached. Failed to fetch (https://api.x.ai/v1/language-models).",
    );
    expect(result.message).not.toContain("xai-secret");
  });

  it("does not call the network when the key or the endpoint is missing", async () => {
    const fetchImpl = async () => {
      throw new Error("fetch should not run");
    };
    const missingKey = await probeGalleryAgent({
      kind: "deepseek",
      url: "https://api.deepseek.com/chat/completions",
      apiKey: "  ",
      fetchImpl,
    });
    expect(missingKey).toMatchObject({ reached: false, ok: false, message: AGENT_PROBE_KEY_REQUIRED });
    const missingUrl = await probeGalleryAgent({ kind: "http", url: "  ", fetchImpl });
    expect(missingUrl).toMatchObject({ reached: false, ok: false, message: AGENT_PROBE_NO_ENDPOINT });
  });

  it("reports a custom endpoint that answers, and a timeout as not reached", async () => {
    const custom = await probeGalleryAgent({
      kind: "http",
      url: "https://agent.example/complete",
      authorization: "Bearer side-key",
      fetchImpl: async (url, init) => {
        expect(url).toBe("https://agent.example/complete");
        expect(init?.headers?.Authorization).toBe("Bearer side-key");
        return { ok: true, status: 204, text: async () => "" };
      },
    });
    expect(custom).toMatchObject({ reached: true, ok: true, message: AGENT_PROBE_REACHED });

    const empty = await probeGalleryAgent({
      kind: "claude",
      apiKey: "sk",
      fetchImpl: async () => ({ ok: true, status: 200, text: async () => JSON.stringify({ data: [] }) }),
    });
    expect(empty.message).toBe(AGENT_PROBE_EMPTY);

    const hung = await probeGalleryAgent({
      kind: "cursor",
      apiKey: "cursor-key",
      timeoutMs: 20,
      fetchImpl: (_url, init) =>
        new Promise((_resolve, reject) => {
          init?.signal?.addEventListener("abort", () => {
            reject(Object.assign(new Error("Aborted"), { name: "AbortError" }));
          });
        }),
    });
    expect(hung.reached).toBe(false);
    expect(hung.ok).toBe(false);
    expect(hung.message).toBe(
      "Not reached. No answer from https://api.cursor.com/v1/models within 20 ms.",
    );
    expect(JSON.stringify(hung)).not.toContain("cursor-key");
  });

});
