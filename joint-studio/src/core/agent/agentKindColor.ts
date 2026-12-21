/**
 * One colour per agent kind so the person can tell Cursor from Claude from Grok
 * at a glance. Hex values live here; the UI only paints them.
 */
export type AgentColorKind =
  | "scripted"
  | "off"
  | "cursor"
  | "claude"
  | "deepseek"
  | "grok"
  | "http"
  | "prompt";

export interface AgentColor {
  kind: AgentColorKind;
  /** sRGB swatch. Distinct hues; not a second theme. */
  hex: string;
}

export const AGENT_COLORS: Record<AgentColorKind, AgentColor> = {
  scripted: { kind: "scripted", hex: "#8A8178" },
  off: { kind: "off", hex: "#A8A29E" },
  cursor: { kind: "cursor", hex: "#6C47FF" },
  claude: { kind: "claude", hex: "#C15F3C" },
  deepseek: { kind: "deepseek", hex: "#2563EB" },
  grok: { kind: "grok", hex: "#E8A317" },
  http: { kind: "http", hex: "#0F766E" },
  prompt: { kind: "prompt", hex: "#0369A1" },
};

const KIND_SET = new Set<string>(Object.keys(AGENT_COLORS));

export function isAgentColorKind(value: string): value is AgentColorKind {
  return KIND_SET.has(value);
}

export function agentColor(kind: AgentColorKind): AgentColor {
  return AGENT_COLORS[kind];
}

/** Chat / gallery saved-agent kind, or the scripted / off provider ids. */
export function agentColorKindFromProvider(input: {
  providerId?: string | null;
  kind?: string | null;
}): AgentColorKind {
  const id = (input.providerId ?? "").trim().toLowerCase();
  if (!id || id === "scripted") return "scripted";
  if (id === "off") return "off";
  const kind = (input.kind ?? "").trim().toLowerCase();
  if (isAgentColorKind(kind) && kind !== "scripted" && kind !== "off") return kind;
  if (kind === "function") return "scripted";
  return "http";
}

/**
 * MCP initialize `clientInfo.name` (Cursor, Claude Code, Grok, …).
 * Unknown names share the HTTP teal so a new client still gets a chip.
 */
export function agentColorKindFromMcpClientName(name: string): AgentColorKind {
  const raw = name.trim().toLowerCase();
  if (!raw) return "http";
  if (/\bcursor\b/.test(raw) || raw.startsWith("cursor")) return "cursor";
  if (/\bclaude\b/.test(raw) || /\banthropic\b/.test(raw) || raw.startsWith("claude")) {
    return "claude";
  }
  if (/\bdeepseek\b/.test(raw) || raw.startsWith("deepseek")) return "deepseek";
  if (/\bgrok\b/.test(raw) || /\bxai\b/.test(raw) || raw.startsWith("grok")) return "grok";
  return "http";
}

/** Short English name for a known MCP client; unknown names stay as sent. */
export function mcpClientDisplayName(name: string): string {
  const trimmed = name.trim();
  const kind = agentColorKindFromMcpClientName(trimmed);
  if (kind === "cursor") return "Cursor";
  if (kind === "claude") return "Claude";
  if (kind === "deepseek") return "DeepSeek";
  if (kind === "grok") return "Grok";
  return trimmed || "MCP";
}
