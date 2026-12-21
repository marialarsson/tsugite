import type { ContinuumMeshModel, ContinuumResult } from "@joint-studio/core";
import { t } from "./i18n";

/**
 * Colours continuum triangles by utilization. A warning overlay, not a stamp.
 * Leaf test id only on the overlay root.
 */
export function ContinuumStressOverlay({
  mesh,
  result,
}: {
  mesh: ContinuumMeshModel;
  result: ContinuumResult;
}) {
  const xs = mesh.nodes.map((node) => node.xMm);
  const ys = mesh.nodes.map((node) => node.yMm);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const width = Math.max(maxX - minX, 1);
  const height = Math.max(maxY - minY, 1);
  const pad = 8;
  const viewW = 280;
  const viewH = 160;
  const scale = Math.min((viewW - pad * 2) / width, (viewH - pad * 2) / height);
  const byId = new Map(mesh.nodes.map((node) => [node.id, node]));
  const utilByElement = new Map(result.elements.map((row) => [row.elementId, row.utilization]));

  function colour(utilization: number): string {
    const u = Math.max(0, Math.min(utilization, 1.5)) / 1.5;
    const r = Math.round(40 + u * 200);
    const g = Math.round(160 - u * 120);
    const b = Math.round(80 - u * 40);
    return `rgb(${r},${g},${b})`;
  }

  function point(nodeId: string): string {
    const node = byId.get(nodeId);
    if (!node) return "0,0";
    const x = pad + (node.xMm - minX) * scale;
    const y = viewH - pad - (node.yMm - minY) * scale;
    return `${x},${y}`;
  }

  return (
    <aside
      className="continuum-stress-overlay"
      data-testid="continuum-stress-overlay"
      aria-label={t("Continuum stress overlay")}
    >
      <h2 className="continuum-stress-title">{t("Continuum stress overlay")}</h2>
      <p className="continuum-stress-note">{t("Utilization colour is a warning, not a building stamp.")}</p>
      <p className="continuum-stress-max" data-testid="continuum-stress-max">
        {t("Max utilization")}: {result.maxUtilization.toFixed(3)}
      </p>
      <svg
        className="continuum-stress-svg"
        viewBox={`0 0 ${viewW} ${viewH}`}
        width={viewW}
        height={viewH}
        role="img"
        aria-label={t("Continuum stress overlay")}
      >
        {mesh.elements.map((element) => {
          const utilization = utilByElement.get(element.id) ?? 0;
          const [a, b, c] = element.nodeIds;
          return (
            <polygon
              key={element.id}
              points={`${point(a)} ${point(b)} ${point(c)}`}
              fill={colour(utilization)}
              stroke="#1a1a1a"
              strokeWidth={0.8}
              data-utilization={utilization.toFixed(3)}
            />
          );
        })}
      </svg>
    </aside>
  );
}
