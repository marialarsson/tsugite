import {
  buildGalleryThumbnail,
  recommendedGalleryResolution,
  type GalleryEntry,
  type JointParams,
  type RankBy,
} from "@joint-studio/core";
import { useMemo, useState } from "react";
import { t } from "./i18n";

/**
 * Full-viewport Tsugite-style gallery: grid of isometric wireframe joint thumbs.
 * Click a cell to adopt that geometry as the working joint.
 */
export function GalleryView({
  entries,
  baseParams,
  selectedIndex,
  onSelect,
  onHover,
  onClose,
  onApplyResolution,
  onAskAgent,
  rankBy = "strength",
  library = "suggested",
}: {
  entries: GalleryEntry[];
  /** Topology / fab settings; each entry supplies its own heightFields. */
  baseParams: JointParams;
  selectedIndex?: number | null;
  onSelect: (index: number) => void;
  onHover?: (index: number | null) => void;
  onClose?: () => void;
  /** Apply a recommended voxel resolution and rebuild the gallery. */
  onApplyResolution?: (resolution: number) => void;
  onAskAgent?: () => void;
  rankBy?: RankBy;
  library?: "suggested" | "mine";
}) {
  const [hover, setHover] = useState<number | null>(null);

  const thumbs = useMemo(() => {
    return entries.map((e) =>
      buildGalleryThumbnail({ ...baseParams, heightFields: e.heightFields }),
    );
  }, [entries, baseParams]);

  const resHint = useMemo(
    () =>
      recommendedGalleryResolution({
        timberCount: baseParams.timberCount,
        resolution: baseParams.resolution,
      }),
    [baseParams.timberCount, baseParams.resolution],
  );

  return (
    <div className="gallery-view" data-testid="gallery-view">
      <header className="gallery-view-header">
        <div className="gallery-view-header-row">
          <h2 className="gallery-view-title">{t("Gallery")}</h2>
          {onClose && (
            <button
              type="button"
              className="gallery-view-close"
              data-testid="gallery-close"
              onClick={onClose}
            >{t("Back to editor")}</button>
          )}
        </div>
        <p className="gallery-view-sub" data-testid="gallery-sort-caption">
          {library === "mine"
            ? t("Your templates · {n} saved for this topology", { n: entries.length })
            : t("Pick a starting joint · {n} valid designs · {sort}", { n: entries.length, sort: sortCaption(rankBy) })}
        </p>
      </header>
      {entries.length === 0 ? (
        <div className="gallery-view-empty" data-testid="gallery-empty">
          <p data-testid="gallery-empty-message">
            {library === "mine"
              ? t("No templates for this topology yet — save the current joint as a named starting point.")
              : t(resHint.message)}
          </p>
          <p className="gallery-view-empty-meta" data-testid="gallery-empty-meta">
            {t("Current resolution {n}", { n: baseParams.resolution })}
            {resHint.resolution !== null
              ? t(" · recommended {n}", { n: resHint.resolution })
              : ""}
            {baseParams.timberCount >= 5
              ? t(" · {n} timbers", { n: baseParams.timberCount })
              : ""}
          </p>
          {library !== "mine" && resHint.resolution !== null && onApplyResolution && (
            <button
              type="button"
              className="primary gallery-view-empty-action"
              data-testid="gallery-apply-recommended-res"
              onClick={() => onApplyResolution(resHint.resolution!)}
            >
              {t("Use resolution {n}", { n: resHint.resolution })}
            </button>
          )}
          {onAskAgent && (
            <button
              type="button"
              className="gallery-view-empty-action"
              data-testid="gallery-empty-ask-agent"
              onClick={onAskAgent}
            >{t("Ask agent for joints")}</button>
          )}
        </div>
      ) : (
        <div className="gallery-thumb-grid" data-testid="gallery-thumb-grid">
          {entries.map((e, i) => {
            const thumb = thumbs[i];
            const active = hover === i || selectedIndex === i;
            const strongest = i === 0;
            return (
              <button
                key={e.id}
                type="button"
                className={`gallery-thumb${active ? " is-active" : ""}${strongest ? " is-strongest" : ""}`}
                data-testid={`gallery-thumb-${i}`}
                aria-label={t("Select gallery joint {n}, strength {score}", { n: i + 1, score: e.strengthScore })}
                onMouseEnter={() => {
                  setHover(i);
                  onHover?.(i);
                }}
                onMouseLeave={() => {
                  setHover(null);
                  onHover?.(null);
                }}
                onFocus={() => {
                  setHover(i);
                  onHover?.(i);
                }}
                onBlur={() => {
                  setHover(null);
                  onHover?.(null);
                }}
                onClick={() => onSelect(i)}
              >
                <svg
                  className="gallery-thumb-svg"
                  viewBox={thumb.viewBox}
                  preserveAspectRatio="xMidYMid meet"
                  aria-hidden
                >
                  {thumb.paths.map((d, pi) => (
                    <path key={pi} d={d} className="gallery-thumb-stroke" />
                  ))}
                </svg>
                <span className="gallery-thumb-meta">
                  <span className="gallery-thumb-rank">
                    #{i + 1}
                    {strongest && (
                      <span
                        className="gallery-thumb-badge"
                        data-testid={`gallery-thumb-${i}-badge`}
                      >{t("Best")}</span>
                    )}
                  </span>
                  <span className="gallery-thumb-strength">
                    strength{" "}
                    <span data-testid={`gallery-thumb-${i}-strength`}>
                      {e.strengthScore}
                    </span>
                  </span>
                  <span className="gallery-thumb-detail">
                    glue {e.contactScore} · fric {e.frictionScore}
                  </span>
                </span>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}

function sortCaption(rankBy: RankBy): string {
  if (rankBy === "friction") return "sorted by friction area, strongest first";
  if (rankBy === "contact") return "sorted by glue / contact area, strongest first";
  return "sorted by joint strength, strongest first";
}
