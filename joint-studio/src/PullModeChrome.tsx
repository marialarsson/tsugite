import type { PullEditSession } from "@joint-studio/core";
import { t } from "./i18n";

export function PullModeBanner({
  session,
  height,
  onExit,
}: {
  session: PullEditSession;
  height: number | false | null | undefined;
  onExit: () => void;
}) {
  return (
    <div className="pull-mode-banner" data-testid="pull-mode-banner" role="status">
      <span className="pull-mode-dot" aria-hidden />
      <div className="pull-mode-text">
        <strong>{t("Pull edit mode")}</strong>
        <span>
          [{session.faces[0][0]},{session.faces[0][1]}]
          {session.faces.length > 1 ? ` · ${session.faces.length} faces` : ""}
          {" · "}h={height} · ← Lower · Raise → · Esc done
        </span>
      </div>
      <button
        type="button"
        className="pull-mode-exit"
        data-testid="pull-mode-exit"
        onClick={onExit}
      >{t("Exit")}</button>
    </div>
  );
}

export function PullModePanel({
  session,
  height,
  onDone,
}: {
  session: PullEditSession;
  height: number | false | null | undefined;
  onDone: () => void;
}) {
  return (
    <div className="pull-mode-panel" data-testid="pull-session-status">
      <strong>{t("Pull edit mode")}</strong>
      <span>
        Face [{session.faces[0][0]},{session.faces[0][1]}]
        {session.faces.length > 1 ? ` +${session.faces.length - 1}` : ""} · h=
        {height}
      </span>
      <button type="button" data-testid="pull-done" onClick={onDone}>{t("Done (Esc)")}</button>
    </div>
  );
}
