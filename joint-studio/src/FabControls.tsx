import { HostSession, type ExporterId, type JointParams } from "@joint-studio/core";
import { MillimetreField } from "./MillimetreField";
import { t } from "./i18n";

export function FabControls({
  params,
  viewShowPath,
  onChange,
  onExport,
  catalogActive = false,
}: {
  params: JointParams;
  viewShowPath: boolean;
  onChange: (fn: (host: HostSession) => void) => void;
  onExport: () => void;
  /** Catalog (non-voxel) joint shown: voxel CNC preview and export are off. */
  catalogActive?: boolean;
}) {
  return (
    <>
      <div className="row">
        <label className="field grow">{t("Milling bit Ø")}<MillimetreField
            testId="bit-dia"
            value={params.fab.bitDiameterMm}
            minimum={0.1}
            step={0.1}
            onCommit={(mm) => onChange((h) => h.setFab({ bitDiameterMm: mm }))}
          />
        </label>
        <label className="field grow">{t("Tolerances")}<MillimetreField
            testId="tol"
            value={params.fab.toleranceMm}
            step={0.05}
            onCommit={(mm) => onChange((h) => h.setFab({ toleranceMm: mm }))}
          />
        </label>
      </div>
      <div className="row">
        <label className="field grow">{t("Milling speed")}<MillimetreField
            testId="fab-feed"
            value={params.fab.feedMmMin}
            minimum={1}
            onCommit={(mm) => onChange((h) => h.setFab({ feedMmMin: mm }))}
          />
        </label>
        <label className="field grow">{t("Spindle")}<MillimetreField
            testId="fab-spindle"
            value={params.fab.spindleRpm}
            minimum={1}
            onCommit={(mm) => onChange((h) => h.setFab({ spindleRpm: mm }))}
          />
        </label>
      </div>
      <label className="check">
        <input
          type="checkbox"
          checked={params.fab.arcInterpolation}
          onChange={(e) => onChange((h) => h.setFab({ arcInterpolation: e.target.checked }))}
        />{t("Arc interpolation")}</label>
      <label className="check">
        <input
          type="checkbox"
          checked={params.fab.incremental}
          onChange={(e) => onChange((h) => h.setFab({ incremental: e.target.checked }))}
        />{t("Incremental depth")}</label>
      <label className="check">
        <input
          type="checkbox"
          data-testid="toggle-paths"
          disabled={catalogActive}
          checked={viewShowPath && !catalogActive}
          onChange={(e) => onChange((h) => h.setView({ showMillingPath: e.target.checked }))}
        />{t("Show milling path (M)")}</label>
      <div className="row">
        <label className="field grow">{t("Format")}<select
            data-testid="exporter"
            value={params.fab.exporterId}
            onChange={(e) => onChange((h) => h.setFab({ exporterId: e.target.value as ExporterId }))}
          >
            <option value="grbl-gcode">{t("*.gcode")}</option>
            <option value="roland-nc">{t("*.nc")}</option>
            <option value="shopbot-sbp">{t("*.sbp")}</option>
          </select>
        </label>
      </div>
      {catalogActive ? (
        <p className="sub" data-testid="cnc-voxel-only-note">{t("3-axis voxel CNC toolpaths and G-code export are only available for voxel joints.")}</p>
      ) : null}
      <button type="button" className="primary full" data-testid="export-gcode" disabled={catalogActive} onClick={onExport}>{t("Export milling path (E)")}</button>
    </>
  );
}
