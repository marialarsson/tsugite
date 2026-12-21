import type {
  HostSession,
  JoineryCatalogStyle,
  JointAssemblyOpen,
  JointTypeMeta,
} from "@joint-studio/core";
import { catalogJointHasSequence, joinerySchematic, JOINERY_GALLERY_STYLES } from "@joint-studio/core";
import { useEffect, useMemo, useState } from "react";
import koshikakeSource from "./references/joints/jp-koshikake-kamatsugi.md?raw";
import { t } from "./i18n";
import { JointVideoPlay } from "./JointVideoPlay";

const STYLE_LABEL: Record<JoineryCatalogStyle, string> = {
  european: "European",
  japanese: "Japanese",
  korean: "Korean",
  voxel: "Voxel",
};

function assemblyAxisLabel(axis: JointAssemblyOpen): string {
  switch (axis) {
    case "drop":
      return "Drop (vertical)";
    case "y":
      return "Sideways (Y)";
    case "explode3":
      return "Three-axis explode";
    default:
      return "Along the beam (X)";
  }
}

/** Label for the motion the open slider plays. */
function assemblyPathLabel(item: JointTypeMeta): string {
  if (!catalogJointHasSequence(item.id)) {
    return item.assemblyOpen ? assemblyAxisLabel(item.assemblyOpen) : "Along the beam (X)";
  }
  if (item.id === "jp-sanpou-shikuchi") return "Post first, then the beams";
  if (item.id === "jp-okkake-daisen-tsugi") return "Pins first, then the scarf";
  if (item.id === "jp-kanawa-tsugi") return "Pin, shift, then lift";
  if (item.id === "jp-igeta-shikuchi") return "Last beam first";
  return "Sequenced assembly";
}

/** Style-tabbed gallery of known joint types — selecting a card loads it in the viewport. */
export function JoineryCatalog({
  host,
  onOpenVoxelGallery,
  onApplied,
}: {
  host: HostSession;
  onOpenVoxelGallery?: () => void;
  /** Called after applyCatalogJoint so the parent can refresh the scene. */
  onApplied?: (result: {
    ok: boolean;
    reason?: string;
    jointTypeId?: string;
    nameEn?: string;
  }) => void;
}) {
  const [tick, setTick] = useState(0);
  const [style, setStyle] = useState<JoineryCatalogStyle>("european");
  const activeCatalogId = host.getViewState().catalogJointId;
  const [selectedId, setSelectedId] = useState<string | null>(() => activeCatalogId);
  useEffect(() => {
    setSelectedId(activeCatalogId);
  }, [activeCatalogId]);
  const [note, setNote] = useState("");

  const sections = useMemo(() => {
    void tick;
    return host.joineryStyleGallery();
  }, [host, tick]);

  const types = sections.find((s) => s.style === style)?.types ?? [];
  const selected = types.find((item) => item.id === selectedId) ?? null;

  function selectJoint(item: JointTypeMeta) {
    setSelectedId(item.id);
    if (item.id === "tsugite-voxel" && onOpenVoxelGallery) {
      const result = host.applyCatalogJoint(item.id);
      onApplied?.({ ...result, nameEn: item.nameEn });
      onOpenVoxelGallery();
      return;
    }
    const result = host.applyCatalogJoint(item.id);
    onApplied?.({ ...result, nameEn: item.nameEn });
  }

  return (
    <div className="joinery-catalog" data-testid="joinery-catalog">
      <p className="stage-blurb">
        {t("Browse known joints by style. Studio stills are ours — not book plate photos.")}
      </p>
      <div className="joinery-style-tabs" role="tablist" aria-label={t("Joinery style")}>
        {JOINERY_GALLERY_STYLES.map((id) => {
          const count = sections.find((s) => s.style === id)?.types.length ?? 0;
          return (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={style === id}
              className={style === id ? "is-active" : undefined}
              data-testid={`joinery-style-${id}`}
              onClick={() => {
                setStyle(id);
              }}
            >
              {t(STYLE_LABEL[id])}
              <span className="joinery-style-count" data-testid={`joinery-style-${id}-count`}>
                {count}
              </span>
            </button>
          );
        })}
      </div>

      {types.length === 0 ? (
        <p className="joinery-gallery-empty" data-testid="joinery-gallery-empty">
          {style === "korean"
            ? t("No Korean joints yet — a source note under references/joints/ is required first.")
            : t("No joints in this style yet.")}
        </p>
      ) : (
        <div className="joinery-gallery-grid" data-testid="joinery-gallery-grid">
          {types.map((item) => (
            <CatalogCard
              key={item.id}
              item={item}
              active={selectedId === item.id}
              onSelect={() => selectJoint(item)}
            />
          ))}
        </div>
      )}

      {selected ? (
        <div className="joinery-gallery-detail" data-testid="joinery-gallery-detail">
          <h4 data-testid="joinery-detail-name">{t(selected.nameEn)}</h4>
          {selected.nameJa ? (
            <p className="sub" data-testid="joinery-detail-name-ja">
              {selected.nameJa}
            </p>
          ) : null}
          <p data-testid="joinery-detail-description">{t(selected.description)}</p>
          {selected.assemblyNote ? (
            <p className="sub" data-testid="joinery-detail-assembly">
              {t("Open/close")}: {t(selected.assemblyNote)}
            </p>
          ) : null}
          <p className="sub">
            {selected.status === "implemented" ? t("Implemented") : t("Planned")}
            {" · "}
            {t("{n} members", { n: selected.memberCount })}
            {selected.assemblyOpen || catalogJointHasSequence(selected.id)
              ? ` · ${t(catalogJointHasSequence(selected.id) ? "Assembly path" : "Assembly axis")}: ${t(assemblyPathLabel(selected))}`
              : ""}
          </p>
          {selected.id === "tsugite-voxel" && onOpenVoxelGallery ? (
            <button
              type="button"
              className="primary"
              data-testid="joinery-open-voxel-gallery"
              onClick={onOpenVoxelGallery}
            >
              {t("Open voxel gallery")}
            </button>
          ) : null}
          <JointVideoPlay host={host} jointTypeId={selected.id} />
        </div>
      ) : null}

      {style === "japanese" ? (
        <>
          <button
            type="button"
            data-testid="joinery-ingest-koshikake"
            onClick={() => {
              const result = host.ingestJointSourceMarkdown(
                "jp-koshikake-kamatsugi",
                koshikakeSource,
              );
              setNote(
                result.ok
                  ? t("Ingested {id}.", { id: result.metaId ?? "jp-koshikake-kamatsugi" })
                  : t("Ingest refused: {reason}.", { reason: result.reason ?? "unknown" }),
              );
              setTick((n) => n + 1);
            }}
          >
            {t("Ingest Koshikake source")}
          </button>
          {note ? <p data-testid="joinery-ingest-note">{note}</p> : null}
        </>
      ) : null}
    </div>
  );
}

function CatalogCard({
  item,
  active,
  onSelect,
}: {
  item: JointTypeMeta;
  active: boolean;
  onSelect: () => void;
}) {
  const still = joinerySchematic(item.id, item.category);
  return (
    <button
      type="button"
      className={`joinery-gallery-card${active ? " is-active" : ""}`}
      data-testid={`joinery-type-${item.id}`}
      aria-pressed={active}
      aria-label={t(item.nameEn)}
      onClick={onSelect}
    >
      <svg
        className="joinery-gallery-svg"
        viewBox={still.viewBox}
        preserveAspectRatio="xMidYMid meet"
        aria-hidden
      >
        {(still.fills ?? []).map((fill, i) => (
          <path
            key={`f-${i}`}
            d={fill.d}
            className={`joinery-gallery-fill is-${fill.tone}`}
          />
        ))}
        {still.paths.map((d, i) => (
          <path key={i} d={d} className="joinery-gallery-stroke" />
        ))}
      </svg>
      <span className="joinery-gallery-card-name">{t(item.nameEn)}</span>
      {item.nameJa ? (
        <span className="joinery-gallery-card-name-ja" lang="ja">
          {item.nameJa}
        </span>
      ) : null}
      <span className="joinery-gallery-card-status">
        {item.status === "implemented" ? t("Implemented") : t("Planned")}
      </span>
    </button>
  );
}
