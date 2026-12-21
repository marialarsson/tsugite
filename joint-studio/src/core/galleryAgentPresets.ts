export type GalleryAgentPresetId = "cursor" | "claude" | "deepseek" | "grok";

export interface GalleryAgentPreset {
  id: GalleryAgentPresetId;
  label: string;
  /** Official endpoint. The form starts here; a saved agent may use another URL. */
  url: string;
  /** Fallback model id before the provider’s live list arrives, and when a saved agent has none. */
  model: string;
  apiKeyHint: string;
}

export const GALLERY_AGENT_PRESETS: readonly GalleryAgentPreset[] = [
  {
    id: "cursor",
    label: "Cursor",
    url: "https://api.cursor.com/v1/agents",
    model: "composer-2.5",
    apiKeyHint: "cursor.com/dashboard/api",
  },
  {
    id: "claude",
    label: "Claude",
    url: "https://api.anthropic.com/v1/messages",
    model: "claude-sonnet-4-6",
    apiKeyHint: "console.anthropic.com",
  },
  {
    id: "deepseek",
    label: "DeepSeek",
    url: "https://api.deepseek.com/chat/completions",
    model: "deepseek-flash",
    apiKeyHint: "platform.deepseek.com",
  },
  {
    id: "grok",
    label: "Grok",
    url: "https://api.x.ai/v1/chat/completions",
    model: "grok-4.7",
    apiKeyHint: "console.x.ai",
  },
] as const;

export function galleryAgentPreset(id: string): GalleryAgentPreset | undefined {
  return GALLERY_AGENT_PRESETS.find((p) => p.id === id);
}

export function isGalleryAgentPresetId(id: string): id is GalleryAgentPresetId {
  return GALLERY_AGENT_PRESETS.some((p) => p.id === id);
}

/** Model id for a saved agent: stored choice, else the preset default. */
export function resolveGalleryAgentModel(
  kind: string,
  model?: string | null,
): string | undefined {
  const trimmed = model?.trim();
  if (trimmed) return trimmed;
  return galleryAgentPreset(kind)?.model;
}

/** Chat or agents URL: a saved override, otherwise the official preset endpoint. */
export function resolveGalleryAgentUrl(kind: string, url?: string | null): string | undefined {
  const trimmed = url?.trim();
  if (trimmed) return trimmed;
  return galleryAgentPreset(kind)?.url;
}
