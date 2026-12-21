/**
 * Tint colours for members named by geometric stability issues.
 */

import type { StabilityIssueSeverity } from "./types.js";

const ERROR_TINT: [number, number, number] = [0.86, 0.22, 0.18];
const WARNING_TINT: [number, number, number] = [0.92, 0.62, 0.12];

function mix(a: number, b: number, t: number): number {
  return a * (1 - t) + b * t;
}

/** Blend RGB triples toward error/warning tint (amount 0.55). */
export function blendStabilityTint(
  r: number,
  g: number,
  b: number,
  severity: StabilityIssueSeverity,
): [number, number, number] {
  const tint = severity === "error" ? ERROR_TINT : WARNING_TINT;
  const t = 0.55;
  return [mix(r, tint[0], t), mix(g, tint[1], t), mix(b, tint[2], t)];
}

export function applyStabilityTint(
  color: [number, number, number],
  severity: StabilityIssueSeverity | null | undefined,
): [number, number, number] {
  if (!severity) return color;
  return blendStabilityTint(color[0], color[1], color[2], severity);
}
