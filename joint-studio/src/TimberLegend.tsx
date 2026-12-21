import type { HostSession } from "@joint-studio/core";
import { t } from "./i18n";

export function TimberLegend({
  identities,
}: {
  identities: ReturnType<HostSession["getTimberIdentities"]>;
}) {
  return (
    <div className="timber-id-list" data-testid="timber-legend">
      <span className="sub">{t("Timbers (house IDs)")}</span>
      <div className="row">
        {identities.map((id) => (
          <span key={id.memberId} className="timber-id-chip" data-testid={`timber-id-${id.code}`}>
            {id.code}
          </span>
        ))}
      </div>
    </div>
  );
}
