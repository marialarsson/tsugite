import { agentColor, type AgentColorKind } from "@joint-studio/core";

/** Quiet colour mark. A disc is a working agent. A ring is a connected MCP client. */
export function AgentColorSwatch({
  kind,
  testId,
  mark = "disc",
}: {
  kind: AgentColorKind;
  testId?: string;
  mark?: "disc" | "ring";
}) {
  const color = agentColor(kind);
  const ring = mark === "ring";
  return (
    <span
      className={`agent-color-swatch${ring ? " is-ring" : ""}`}
      data-agent-kind={kind}
      data-agent-mark={mark}
      data-testid={testId}
      style={
        ring
          ? { background: "transparent", boxShadow: `inset 0 0 0 2px ${color.hex}` }
          : { background: color.hex }
      }
      aria-hidden="true"
    />
  );
}
