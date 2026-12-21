import type { EvaluationResult } from "./types.js";

/** Human-readable validity failures the gallery agent must not repeat. */
export function evaluationFailureReasons(
  evaluation: EvaluationResult,
  timberCount: number,
): string[] {
  const reasons: string[] = [];
  const noc = Math.max(0, timberCount);
  if (!evaluation.interlock) {
    reasons.push("assembly does not interlock (a timber can still slide)");
  }
  for (let n = 0; n < noc; n++) {
    const id = `T-${String(n + 1).padStart(2, "0")}`;
    if (evaluation.connected[n] === false) {
      reasons.push(`${id} is not connected to its fixed sides`);
    }
    if (evaluation.bridged[n] === false) {
      reasons.push(`${id} is not bridged between both fixed sides`);
    }
    if (evaluation.interlocks[n] === false) {
      reasons.push(`${id} has extra slide directions`);
    }
    if (evaluation.checker[n]) {
      reasons.push(`${id} has a checkerboard voxel pattern`);
    }
    if (evaluation.breakable[n]) {
      reasons.push(`${id} has breakable short-grain voxels`);
    }
    if (evaluation.fabDirectionOk[n] === false) {
      reasons.push(`${id} has no fabricable milling direction`);
    }
  }
  return reasons;
}
