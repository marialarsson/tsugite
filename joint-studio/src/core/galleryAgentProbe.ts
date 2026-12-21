import { httpErrorMessage, redactAgentSecrets } from "./galleryAgentLog.js";
import {
  galleryAgentModelHeaders,
  galleryAgentModelsUrl,
  parseGalleryAgentModelIds,
} from "./galleryAgentModels.js";
import { isGalleryAgentPresetId, resolveGalleryAgentUrl } from "./galleryAgentPresets.js";
import type { GalleryAgentFetch } from "./galleryAgents.js";

/** A settings check waits this long, then reports that the provider did not answer. */
export const GALLERY_AGENT_PROBE_TIMEOUT_MS = 12_000;

export const AGENT_PROBE_REACHED = "Reached.";
export const AGENT_PROBE_NOT_REACHED = "Not reached.";
export const AGENT_PROBE_KEY_REQUIRED = "API key required to check this provider.";
export const AGENT_PROBE_NO_ENDPOINT = "This provider has no endpoint.";
export const AGENT_PROBE_EMPTY = "The API answered with an empty model list.";

export interface GalleryAgentProbe {
  /** The provider returned an HTTP status. A network failure or a timeout is false. */
  reached: boolean;
  /** A model list came back, or a custom endpoint returned a success status. */
  ok: boolean;
  status?: number;
  url: string;
  /** English sentence. It never includes the API key. */
  message: string;
}

/**
 * Ask whether a saved agent provider answers.
 * Cursor, Claude, DeepSeek, and Grok use their model-list address.
 * A custom HTTP or prompt agent is asked with GET on its own address.
 * Neither path starts a chat.
 */
export async function probeGalleryAgent(options: {
  kind: string;
  url?: string;
  apiKey?: string;
  authorization?: string;
  fetchImpl?: GalleryAgentFetch;
  timeoutMs?: number;
}): Promise<GalleryAgentProbe> {
  const kind = options.kind.trim();
  const endpoint = (options.url?.trim() || resolveGalleryAgentUrl(kind) || "").trim();
  const secret = stripBearer(options.apiKey || options.authorization || "");
  if (isGalleryAgentPresetId(kind)) {
    const modelsUrl = endpoint ? galleryAgentModelsUrl(kind, endpoint) : undefined;
    if (!modelsUrl) return closed(AGENT_PROBE_NO_ENDPOINT, endpoint);
    if (!secret) return closed(AGENT_PROBE_KEY_REQUIRED, modelsUrl);
    return ask(modelsUrl, galleryAgentModelHeaders(kind, secret), options, true);
  }
  if (!endpoint) return closed(AGENT_PROBE_NO_ENDPOINT, "");
  const headers: Record<string, string> = { Accept: "application/json, text/plain" };
  const auth = (options.authorization || options.apiKey || "").trim();
  if (auth) headers.Authorization = /^bearer\s+/i.test(auth) ? auth : `Bearer ${auth}`;
  return ask(endpoint, headers, options, false);
}

function closed(message: string, url: string): GalleryAgentProbe {
  return { reached: false, ok: false, url, message };
}

async function ask(
  url: string,
  headers: Record<string, string>,
  options: { fetchImpl?: GalleryAgentFetch; timeoutMs?: number },
  expectModels: boolean,
): Promise<GalleryAgentProbe> {
  const fetchImpl = options.fetchImpl ?? defaultFetch();
  const timeoutMs = options.timeoutMs ?? GALLERY_AGENT_PROBE_TIMEOUT_MS;
  const controller = new AbortController();
  let timer: ReturnType<typeof setTimeout> | undefined;
  let timedOut = false;
  const timeout = new Promise<never>((_, reject) => {
    timer = setTimeout(() => {
      timedOut = true;
      controller.abort();
      reject(notReached());
    }, Math.max(1, timeoutMs));
  });
  try {
    const response = await Promise.race([
      fetchImpl(url, { method: "GET", headers, signal: controller.signal }),
      timeout,
    ]);
    const text = await response.text();
    if (!response.ok) {
      return {
        reached: true,
        ok: false,
        status: response.status,
        url,
        message: httpAnswer(url, response.status, text),
      };
    }
    if (expectModels && parseGalleryAgentModelIds(tryJson(text)).length === 0) {
      return { reached: true, ok: false, status: response.status, url, message: AGENT_PROBE_EMPTY };
    }
    return { reached: true, ok: true, status: response.status, url, message: AGENT_PROBE_REACHED };
  } catch (err) {
    const reason = timedOut ? timeoutReason(url, timeoutMs) : failureReason(err, url);
    return { reached: false, ok: false, url, message: `${AGENT_PROBE_NOT_REACHED} ${reason}` };
  } finally {
    if (timer) clearTimeout(timer);
  }
}

function notReached(): Error {
  const err = new Error(AGENT_PROBE_NOT_REACHED);
  err.name = "AgentProbeTimeout";
  return err;
}

/** Wait written so the settings line can name it: "12 s" or "20 ms". */
export function probeWaitLabel(timeoutMs: number): string {
  if (timeoutMs >= 1000 && timeoutMs % 1000 === 0) return `${timeoutMs / 1000} s`;
  return `${timeoutMs} ms`;
}

function timeoutReason(url: string, timeoutMs: number): string {
  return `No answer from ${url} within ${probeWaitLabel(timeoutMs)}.`;
}

function failureReason(err: unknown, url: string): string {
  const raw = err instanceof Error ? err.message : String(err);
  const message = clip(redactAgentSecrets(raw).replace(/\s+/g, " ").trim());
  const useful = message && message !== "Aborted" && message !== AGENT_PROBE_NOT_REACHED;
  const reason = useful ? message : "The request was cancelled.";
  if (reason.includes(url)) return reason.endsWith(".") ? reason : `${reason}.`;
  return `${reason.replace(/\.$/, "")} (${url}).`;
}

function httpAnswer(url: string, status: number, text: string): string {
  const full = httpErrorMessage(url, status, tryJson(text), text);
  const prefix = `Gallery agent HTTP ${status} at ${url}`;
  const detail = clip(full.startsWith(prefix) ? full.slice(prefix.length).replace(/^:\s*/, "").trim() : "");
  if (!detail) return `The API answered with HTTP ${status} at ${url}.`;
  return `The API answered with HTTP ${status} at ${url}: ${detail}`;
}

function clip(text: string): string {
  if (text.length <= 280) return text;
  return `${text.slice(0, 277)}…`;
}

function stripBearer(value: string): string {
  return value.replace(/^Bearer\s+/i, "").trim();
}

function defaultFetch(): GalleryAgentFetch {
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
