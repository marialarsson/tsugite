import {
  formatGalleryAgentPrompt,
  parseGalleryAgentResponse,
  type GalleryAgentRequest,
  type GalleryAgentResponse,
} from "./galleryAgent.js";
import { abortableWait, throwIfAborted } from "./galleryAgentTask.js";
import {
  createHttpGalleryAgent,
  createPromptGalleryAgent,
  createPromptHttpGalleryAgent,
  type GalleryAgent,
  type GalleryAgentConfig,
  type GalleryAgentFetch,
  type GalleryAgentFetchInit,
} from "./galleryAgents.js";
import {
  galleryAgentPreset,
  isGalleryAgentPresetId,
  resolveGalleryAgentModel,
  resolveGalleryAgentUrl,
  type GalleryAgentPresetId,
} from "./galleryAgentPresets.js";
import {
  httpErrorMessage,
  wrapGalleryAgentFetch,
  type GalleryAgentLogListener,
} from "./galleryAgentLog.js";

export interface PresetAgentOptions {
  id: string;
  apiKey: string;
  /** Overrides the preset default model when set. */
  model?: string;
  /** Overrides the official preset endpoint when set. */
  url?: string;
  fetchImpl?: GalleryAgentFetch;
  onLog?: GalleryAgentLogListener;
  /** Test hook — skip real delays while polling Cursor. */
  wait?: (ms: number) => Promise<void>;
  pollMs?: number;
  maxPolls?: number;
}

const SYSTEM =
  "You propose interlocking timber joints. Reply with JSON only: { \"proposals\": [ { \"heightFields\": number[][][] } ] }. No markdown.";

export function galleryAgentFromConfig(
  config: GalleryAgentConfig,
  fetchImpl?: GalleryAgentFetch,
  onLog?: GalleryAgentLogListener,
): GalleryAgent {
  if (isGalleryAgentPresetId(config.kind)) {
    const apiKey = config.apiKey?.trim() || stripBearer(config.authorization);
    if (!apiKey) throw new Error(`API key required for ${config.kind}`);
    return createPresetGalleryAgent(config.kind, {
      id: config.id,
      apiKey,
      model: config.model,
      url: config.url,
      fetchImpl,
      onLog,
    });
  }
  if (!config.url) throw new Error("Gallery agent URL is required");
  const headers = config.authorization
    ? { Authorization: config.authorization }
    : undefined;
  if (config.kind === "prompt") {
    return createPromptHttpGalleryAgent({
      id: config.id,
      label: config.label,
      url: config.url,
      headers,
      fetchImpl,
      onLog,
    });
  }
  return createHttpGalleryAgent({
    id: config.id,
    label: config.label,
    url: config.url,
    headers,
    fetchImpl,
    onLog,
  });
}

export function createPresetGalleryAgent(
  provider: GalleryAgentPresetId,
  options: PresetAgentOptions,
): GalleryAgent {
  if (provider === "cursor") return createCursorGalleryAgent(options);
  if (provider === "claude") return createClaudeGalleryAgent(options);
  if (provider === "grok") return createGrokGalleryAgent(options);
  return createDeepSeekGalleryAgent(options);
}

export function createClaudeGalleryAgent(options: PresetAgentOptions): GalleryAgent {
  const preset = galleryAgentPreset("claude")!;
  const model = resolveGalleryAgentModel("claude", options.model)!;
  const url = resolveGalleryAgentUrl("claude", options.url)!;
  const fetchImpl = wrapGalleryAgentFetch(requireFetch(options.fetchImpl), options.onLog);
  return createPromptGalleryAgent({
    id: options.id,
    label: preset.label,
    kind: "claude",
    async complete(prompt) {
      const response = await postJson(fetchImpl, url, {
        "x-api-key": options.apiKey,
        "anthropic-version": "2023-06-01",
      }, {
        model,
        max_tokens: 8192,
        system: SYSTEM,
        messages: [{ role: "user", content: prompt }],
      });
      const content = asRecord(response).content;
      if (Array.isArray(content)) {
        const text = content
          .map((block) => {
            const rec = asRecord(block);
            return typeof rec.text === "string" ? rec.text : "";
          })
          .join("\n")
          .trim();
        if (text) return text;
      }
      throw new Error("Claude response had no text");
    },
  });
}

export function createDeepSeekGalleryAgent(options: PresetAgentOptions): GalleryAgent {
  return createOpenAiChatGalleryAgent("deepseek", options);
}

/** xAI chat completions. Same JSON shape as DeepSeek, different endpoint and key. */
export function createGrokGalleryAgent(options: PresetAgentOptions): GalleryAgent {
  return createOpenAiChatGalleryAgent("grok", options);
}

function createOpenAiChatGalleryAgent(
  kind: "deepseek" | "grok",
  options: PresetAgentOptions,
): GalleryAgent {
  const preset = galleryAgentPreset(kind)!;
  const model = resolveGalleryAgentModel(kind, options.model)!;
  const url = resolveGalleryAgentUrl(kind, options.url)!;
  const fetchImpl = wrapGalleryAgentFetch(requireFetch(options.fetchImpl), options.onLog);
  return createPromptGalleryAgent({
    id: options.id,
    label: preset.label,
    kind,
    async complete(prompt) {
      const response = await postJson(fetchImpl, url, {
        Authorization: `Bearer ${options.apiKey}`,
      }, {
        model,
        temperature: 0.2,
        messages: [
          { role: "system", content: SYSTEM },
          { role: "user", content: prompt },
        ],
      });
      const text = openAiMessageText(response);
      if (!text) throw new Error(`${preset.label} response had no text`);
      return text;
    },
  });
}

/**
 * Cursor Cloud Agents (no-repo). POST /v1/agents then poll the run until it finishes.
 */
export function createCursorGalleryAgent(options: PresetAgentOptions): GalleryAgent {
  const preset = galleryAgentPreset("cursor")!;
  const model = resolveGalleryAgentModel("cursor", options.model)!;
  const url = resolveGalleryAgentUrl("cursor", options.url)!;
  const fetchImpl = wrapGalleryAgentFetch(requireFetch(options.fetchImpl), options.onLog);
  const wait = options.wait ?? ((ms: number) => new Promise<void>((r) => setTimeout(r, ms)));
  const pollMs = options.pollMs ?? 2000;
  const maxPolls = options.maxPolls ?? 90;

  return {
    id: options.id,
    label: preset.label,
    kind: "cursor",
    async propose(request, onProgress, signal) {
      const prompt = formatGalleryAgentPrompt(request);
      throwIfAborted(signal);
      onProgress?.({
        phase: "sending",
        message: "Sending joint request to Cursor…",
        slow: true,
      });
      const created = await postJson(fetchImpl, url, cursorAuth(options.apiKey), {
        name: "WoodStruct gallery",
        prompt: {
          text: `${SYSTEM}\n\n${prompt}`,
        },
        model: { id: model },
      }, signal);
      const ids = cursorRunIds(created);
      const immediate = cursorRunResult(created);
      if (immediate) return parseGalleryAgentResponse(immediate);

      onProgress?.({
        phase: "waiting",
        message: "Cursor is calculating joints. This can take a few minutes.",
        slow: true,
      });
      const started = Date.now();
      for (let i = 0; i < maxPolls; i++) {
        throwIfAborted(signal);
        const runUrl = `${cursorAgentBase(url)}/${ids.agentId}/runs/${ids.runId}`;
        const run = await getJson(fetchImpl, runUrl, cursorAuth(options.apiKey), signal);
        const status = String(asRecord(run).status ?? "").toUpperCase();
        if (status === "FINISHED") {
          const result = cursorRunResult(run);
          if (!result) throw new Error("Cursor run finished without a result");
          return parseGalleryAgentResponse(result);
        }
        if (status === "ERROR" || status === "CANCELLED" || status === "EXPIRED") {
          throw new Error(`Cursor run ${status.toLowerCase()}`);
        }
        const elapsedSec = Math.round((Date.now() - started) / 1000);
        onProgress?.({
          phase: "polling",
          message: `Still waiting on Cursor (${elapsedSec}s). This can take a few minutes.`,
          slow: true,
        });
        if (signal) await abortableWait(pollMs, signal);
        else await wait(pollMs);
      }
      throw new Error("Cursor agent timed out");
    },
  };
}

function cursorAuth(apiKey: string): Record<string, string> {
  return { Authorization: `Bearer ${apiKey}` };
}

function cursorAgentBase(createUrl: string): string {
  return createUrl.replace(/\/$/, "");
}

function cursorRunIds(created: unknown): { agentId: string; runId: string } {
  const rec = asRecord(created);
  const agent = asRecord(rec.agent);
  const run = asRecord(rec.run);
  const agentId = str(agent.id) ?? str(rec.agentId) ?? str(rec.id);
  const runId = str(run.id) ?? str(agent.latestRunId) ?? str(rec.latestRunId);
  if (!agentId || !runId) throw new Error("Cursor create response missing agent/run id");
  return { agentId, runId };
}

function cursorRunResult(payload: unknown): string | undefined {
  const rec = asRecord(payload);
  const run = asRecord(rec.run);
  const result = rec.result ?? run.result;
  return typeof result === "string" && result.trim() ? result : undefined;
}

function openAiMessageText(payload: unknown): string | undefined {
  const rec = asRecord(payload);
  const choices = rec.choices;
  if (!Array.isArray(choices) || !choices[0]) return undefined;
  const message = asRecord(asRecord(choices[0]).message);
  return typeof message.content === "string" ? message.content : undefined;
}

async function postJson(
  fetchImpl: GalleryAgentFetch,
  url: string,
  headers: Record<string, string>,
  body: unknown,
  signal?: AbortSignal,
): Promise<unknown> {
  return requestJson(fetchImpl, url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
      ...headers,
    },
    body: JSON.stringify(body),
    signal,
  });
}

async function getJson(
  fetchImpl: GalleryAgentFetch,
  url: string,
  headers: Record<string, string>,
  signal?: AbortSignal,
): Promise<unknown> {
  return requestJson(fetchImpl, url, {
    method: "GET",
    headers: { Accept: "application/json", ...headers },
    signal,
  });
}

async function requestJson(
  fetchImpl: GalleryAgentFetch,
  url: string,
  init: GalleryAgentFetchInit,
): Promise<unknown> {
  const response = await fetchImpl(url, init);
  const text = await response.text();
  const parsed = tryJson(text);
  if (!response.ok) {
    throw new Error(httpErrorMessage(url, response.status, parsed, text));
  }
  return parsed ?? text;
}

function requireFetch(fetchImpl?: GalleryAgentFetch): GalleryAgentFetch {
  if (fetchImpl) return fetchImpl;
  const impl = (globalThis as { fetch?: GalleryAgentFetch }).fetch;
  if (!impl) throw new Error("fetch is not available");
  return impl;
}

function tryJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" ? (value as Record<string, unknown>) : {};
}

function str(value: unknown): string | undefined {
  return typeof value === "string" && value ? value : undefined;
}

function stripBearer(value?: string): string {
  if (!value) return "";
  return value.replace(/^Bearer\s+/i, "").trim();
}
