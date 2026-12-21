import {
  buildGalleryAgentRequest,
  formatGalleryAgentPrompt,
  parseGalleryAgentResponse,
  type GalleryAgentRequest,
  type GalleryAgentResponse,
} from "./galleryAgent.js";
import { proposeGalleryAgentJoints } from "./galleryAgentPropose.js";
import type { GalleryAgentProgressListener } from "./galleryAgentProgress.js";
import {
  httpErrorMessage,
  wrapGalleryAgentFetch,
  type GalleryAgentLogListener,
} from "./galleryAgentLog.js";

export type GalleryAgentKind = "http" | "prompt" | "function" | "cursor" | "claude" | "deepseek" | "grok";

export interface GalleryAgentFetchInit {
  method?: string;
  headers?: Record<string, string>;
  body?: string;
  signal?: AbortSignal;
}

export interface GalleryAgentFetchResponse {
  ok: boolean;
  status: number;
  text(): Promise<string>;
}

export type GalleryAgentFetch = (
  url: string,
  init?: GalleryAgentFetchInit,
) => Promise<GalleryAgentFetchResponse>;

function defaultFetch(): GalleryAgentFetch {
  const impl = (globalThis as { fetch?: GalleryAgentFetch }).fetch;
  if (!impl) throw new Error("fetch is not available");
  return impl;
}

/**
 * Pluggable gallery search backend. Cursor, HTTP sidecars, and tests all
 * implement this — the host never trusts agent scores.
 */
export interface GalleryAgent {
  id: string;
  label: string;
  kind: GalleryAgentKind;
  propose(
    request: GalleryAgentRequest,
    onProgress?: GalleryAgentProgressListener,
    signal?: AbortSignal,
  ): Promise<GalleryAgentResponse>;
}

export const LOCAL_GALLERY_AGENT_ID = "local-search";

export function isBuiltInGalleryAgentId(id: string): boolean {
  return id === LOCAL_GALLERY_AGENT_ID;
}

/** Always-available proposer. The host still evaluates and only saves valid joints. */
export function createLocalGalleryAgent(
  options: { budget?: number } = {},
): GalleryAgent {
  return createFunctionGalleryAgent({
    id: LOCAL_GALLERY_AGENT_ID,
    label: "Built-in search",
    propose: (request) => ({
      proposals: proposeGalleryAgentJoints(request, { budget: options.budget }),
    }),
  });
}

export function createFunctionGalleryAgent(input: {
  id: string;
  label: string;
  propose: (request: GalleryAgentRequest) => Promise<GalleryAgentResponse> | GalleryAgentResponse;
}): GalleryAgent {
  return {
    id: input.id,
    label: input.label,
    kind: "function",
    propose: async (request, onProgress, signal) => {
      if (signal?.aborted) throw Object.assign(new Error("Aborted"), { name: "AbortError" });
      onProgress?.({
        phase: "waiting",
        message: `Asking ${input.label}…`,
      });
      return parseGalleryAgentResponse(await input.propose(request));
    },
  };
}

/** POST the structured request; expect `{ proposals: [...] }`. */
export function createHttpGalleryAgent(input: {
  id: string;
  label: string;
  url: string;
  headers?: Record<string, string>;
  fetchImpl?: GalleryAgentFetch;
  onLog?: GalleryAgentLogListener;
}): GalleryAgent {
  const fetchImpl = wrapGalleryAgentFetch(input.fetchImpl ?? defaultFetch(), input.onLog);
  return {
    id: input.id,
    label: input.label,
    kind: "http",
    async propose(request, onProgress, signal) {
      onProgress?.({
        phase: "sending",
        message: `Sending joint request to ${input.label}…`,
      });
      const response = await fetchImpl(input.url, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json, text/plain",
          ...input.headers,
        },
        body: JSON.stringify(request),
        signal,
      });
      const text = await response.text();
      if (!response.ok) {
        throw new Error(httpErrorMessage(input.url, response.status, parseMaybeJson(text), text));
      }
      return parseGalleryAgentResponse(parseMaybeJson(text));
    },
  };
}

/**
 * Prompt-style agent (Cursor SDK, any complete(prompt) model).
 * Pass `Agent.prompt` (or a sidecar that wraps it) as `complete`.
 */
export function createPromptGalleryAgent(input: {
  id: string;
  label: string;
  kind?: GalleryAgentKind;
  complete: (
    prompt: string,
    request: GalleryAgentRequest,
    signal?: AbortSignal,
  ) => Promise<string> | string;
}): GalleryAgent {
  return {
    id: input.id,
    label: input.label,
    kind: input.kind ?? "prompt",
    async propose(request, onProgress, signal) {
      if (signal?.aborted) throw Object.assign(new Error("Aborted"), { name: "AbortError" });
      const slow = (input.kind ?? "prompt") === "cursor";
      onProgress?.({
        phase: "sending",
        message: `Sending joint request to ${input.label}…`,
        slow,
      });
      if (slow) {
        onProgress?.({
          phase: "waiting",
          message: "Cursor is calculating joints. This can take a few minutes.",
          slow: true,
        });
      } else {
        onProgress?.({
          phase: "waiting",
          message: `Waiting for ${input.label}…`,
        });
      }
      const prompt = formatGalleryAgentPrompt(request);
      const raw = await input.complete(prompt, request, signal);
      return parseGalleryAgentResponse(raw);
    },
  };
}

/** Prompt agent that POSTs `{ prompt, request }` to a sidecar (e.g. Cursor bridge). */
export function createPromptHttpGalleryAgent(input: {
  id: string;
  label: string;
  url: string;
  headers?: Record<string, string>;
  fetchImpl?: GalleryAgentFetch;
  onLog?: GalleryAgentLogListener;
}): GalleryAgent {
  const fetchImpl = wrapGalleryAgentFetch(input.fetchImpl ?? defaultFetch(), input.onLog);
  return createPromptGalleryAgent({
    id: input.id,
    label: input.label,
    async complete(prompt, request, signal) {
      const response = await fetchImpl(input.url, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json, text/plain",
          ...input.headers,
        },
        body: JSON.stringify({ prompt, request, task: request.task }),
        signal,
      });
      const text = await response.text();
      if (!response.ok) {
        throw new Error(httpErrorMessage(input.url, response.status, parseMaybeJson(text), text));
      }
      const parsed = parseMaybeJson(text);
      if (parsed && typeof parsed === "object") {
        const record = parsed as Record<string, unknown>;
        if (typeof record.text === "string") return record.text;
        if (typeof record.result === "string") return record.result;
      }
      return text;
    },
  });
}

/** Persisted user-facing agent (no secrets in documents or feedback packets). */
export interface GalleryAgentConfig {
  id: string;
  label: string;
  kind: Exclude<GalleryAgentKind, "function">;
  url?: string;
  /** Provider model id (Cursor / Claude / DeepSeek / Grok). Omitted → preset default. */
  model?: string;
  apiKey?: string;
  authorization?: string;
}

/** Patch one saved agent by id (e.g. change model; keep the API key). */
export function patchGalleryAgentConfig(
  configs: GalleryAgentConfig[],
  id: string,
  patch: Partial<Omit<GalleryAgentConfig, "id">>,
): GalleryAgentConfig[] {
  return configs.map((config) => (config.id === id ? { ...config, ...patch } : config));
}

export { buildGalleryAgentRequest, formatGalleryAgentPrompt };

function parseMaybeJson(text: string): unknown {
  const trimmed = text.trim();
  try {
    return JSON.parse(trimmed);
  } catch {
    return trimmed;
  }
}
