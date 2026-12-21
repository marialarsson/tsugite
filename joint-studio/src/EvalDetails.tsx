import type { EvaluationResult } from "@joint-studio/core";

export function EvalDetails({ evaluation }: { evaluation: EvaluationResult }) {
  return (
    <div className="meta" data-testid="evaluation-details">
      {`connected: ${evaluation.connected.join(", ")}
bridged: ${evaluation.bridged.join(", ")}
interlock: ${evaluation.interlock}
slides: ${evaluation.slideCounts.join(", ")}
fabOk: ${evaluation.fabDirectionOk.join(", ")}
checker: ${evaluation.checker.join(", ")}
breakable (weak): ${evaluation.breakable.join(", ")}
contact (strong): ${evaluation.contactCounts.map((c) => (c < 0 ? "n/a" : c)).join(", ")}
friction: ${evaluation.frictionCounts.map((c) => (c < 0 ? "n/a" : c)).join(", ")}`}
    </div>
  );
}
