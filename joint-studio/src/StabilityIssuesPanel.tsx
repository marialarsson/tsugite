import type { StabilityIssue } from "@joint-studio/core";
import { t } from "./i18n";

/**
 * Lists geometric frame stability issues for the open assembly.
 * Leaf test ids on the issue message and waive controls only.
 */
export function StabilityIssuesPanel({
  issues,
  onWaive,
}: {
  issues: StabilityIssue[];
  onWaive?: (issueId: string, reason: string) => void;
}) {
  if (issues.length === 0) return null;

  return (
    <aside className="stability-issues-panel" aria-label={t("Stability issues")}>
      <h2 className="stability-issues-title">{t("Stability issues")}</h2>
      <p className="stability-issues-note">{t("A waiver is not a building stamp.")}</p>
      <ul className="stability-issues-list">
        {issues.map((issue) => (
          <li
            key={issue.id}
            className={`stability-issue severity-${issue.severity}${issue.waived ? " waived" : ""}`}
          >
            <p
              className="stability-issue-message"
              data-testid={`stability-issue-${issue.id}`}
              data-code={issue.code}
              data-severity={issue.severity}
            >
              {issue.message}
            </p>
            {issue.waived && issue.waiveReason ? (
              <p className="stability-issue-waived" data-testid={`stability-issue-waived-${issue.id}`}>
                {t("Waived")}: {issue.waiveReason}
              </p>
            ) : null}
            {!issue.waived && issue.severity === "warning" && onWaive ? (
              <StabilityWaiveForm issueId={issue.id} onWaive={onWaive} />
            ) : null}
          </li>
        ))}
      </ul>
    </aside>
  );
}

function StabilityWaiveForm({
  issueId,
  onWaive,
}: {
  issueId: string;
  onWaive: (issueId: string, reason: string) => void;
}) {
  return (
    <form
      className="stability-issue-waive"
      onSubmit={(event) => {
        event.preventDefault();
        const form = event.currentTarget;
        const field = form.elements.namedItem("reason") as HTMLInputElement | null;
        const reason = field?.value ?? "";
        onWaive(issueId, reason);
      }}
    >
      <input
        name="reason"
        type="text"
        placeholder={t("Waive with reason")}
        data-testid={`stability-issue-waive-${issueId}`}
        aria-label={t("Waive with reason")}
      />
      <button type="submit" data-testid={`stability-issue-waive-save-${issueId}`}>
        {t("Waive warning")}
      </button>
    </form>
  );
}
