import { OVERLAY_COLORS, type HostSession } from "@joint-studio/core";
import { t } from "./i18n";

export function OverlayLegend({
  overlays,
  showFeedback,
  showContact,
  showFriction,
}: {
  overlays: ReturnType<HostSession["getOverlays"]> | null;
  showFeedback: boolean;
  showContact: boolean;
  showFriction: boolean;
}) {
  if (!overlays || (!showFeedback && !showContact && !showFriction)) return null;
  const items = [
    showFeedback &&
      overlays.unconnectedBoxes.length > 0 && {
        c: OVERLAY_COLORS.unconnected,
        t: "a unconnected",
        pattern: undefined as undefined | "dots" | "triangles",
      },
    showFeedback &&
      overlays.unbridgedParts.length > 0 && {
        c: OVERLAY_COLORS.unbridgedLegend,
        t: "b unbridged",
        pattern: undefined as undefined | "dots" | "triangles",
      },
    showFeedback &&
      overlays.unfabTimbers.length > 0 && {
        c: OVERLAY_COLORS.unfab,
        t: "c unfab",
        pattern: undefined as undefined | "dots" | "triangles",
      },
    showFeedback &&
      overlays.checkerLines.length > 0 && {
        c: OVERLAY_COLORS.checker,
        t: "d checker",
        pattern: undefined as undefined | "dots" | "triangles",
      },
    showFeedback &&
      overlays.slideArrows.length > 0 && {
        c: OVERLAY_COLORS.slidesOk,
        t: "e slides",
        pattern: undefined as undefined | "dots" | "triangles",
      },
    showFeedback &&
      overlays.tooFreeTimbers.length > 0 && {
        c: OVERLAY_COLORS.tooFree,
        t: "e too free",
        pattern: undefined as undefined | "dots" | "triangles",
      },
    showFeedback &&
      overlays.weakBoxes.length > 0 && {
        c: OVERLAY_COLORS.weak,
        t: "f weak grain",
        pattern: undefined as undefined | "dots" | "triangles",
      },
    showContact &&
      overlays.contactQuads.length > 0 && {
        c: OVERLAY_COLORS.contact,
        t: "g glue ···",
        pattern: "dots" as const,
      },
    showFriction &&
      overlays.frictionQuads.length > 0 && {
        c: OVERLAY_COLORS.friction,
        t: "h friction △",
        pattern: "triangles" as const,
      },
  ].filter(Boolean) as Array<{ c: string; t: string; pattern?: "dots" | "triangles" }>;
  if (!items.length) {
    return <p className="overlay-legend" data-testid="overlay-legend">{t("Overlays: none active")}</p>;
  }
  return (
    <p className="overlay-legend" data-testid="overlay-legend">
      {items.map((it) => (
        <span
          key={it.t}
          className={
            it.pattern === "dots"
              ? "legend-swatch legend-swatch-dots"
              : it.pattern === "triangles"
                ? "legend-swatch legend-swatch-triangles"
                : "legend-swatch"
          }
          style={
            it.pattern
              ? undefined
              : { background: it.c, color: swatchInk(it.c) }
          }
        >
          {it.t}
        </span>
      ))}
    </p>
  );
}

function swatchInk(hex: string): string {
  const h = hex.replace("#", "");
  if (h.length < 6) return "#fff";
  const r = parseInt(h.slice(0, 2), 16);
  const g = parseInt(h.slice(2, 4), 16);
  const b = parseInt(h.slice(4, 6), 16);
  const lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
  return lum > 0.55 ? "#1a1a1a" : "#ffffff";
}
