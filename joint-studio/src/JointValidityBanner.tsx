import { t } from "./i18n";
/**
 * Always-visible joint validity strip (top of the viewport).
 */
export function JointValidityBanner({
  valid,
  name,
}: {
  valid: boolean;
  name: string;
}) {
  return (
    <div
      className={`joint-validity ${valid ? "ok" : "bad"}`}
      data-testid="evaluation-status"
      role="status"
      aria-live="polite"
    >
      <span className="joint-validity-dot" aria-hidden />
      <strong data-testid="evaluation-validity-label">
        {valid ? t("Valid joint") : t("Invalid joint")}
      </strong>
      <span className="joint-validity-name">— {t(name)}</span>
    </div>
  );
}
