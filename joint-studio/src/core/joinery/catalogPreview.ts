/**
 * Catalog joint 3D preview for the joint studio.
 * Millimetre stock from adaptToStock → angled solids for both mating pieces.
 * Not book plates; not voxel height fields.
 */

import type { LineGeometry } from "../outlineGeometry.js";
import type { MeshData } from "../types.js";
import type { AdaptedJointLayout } from "./types.js";
import {
  emptyBuffers,
  meshCentroid,
  meshHasAngledFaces,
  setBufferTimberColors,
  toMeshData,
  type CatalogOpenAxis,
  type Vec3,
} from "./catalogPreviewMesh.js";
import {
  catalogAssemblyPathFor,
  catalogPieceOffsetScene,
} from "./catalogAssemblyPath.js";
import { solidsForLayout } from "./catalogPreviewSolids.js";
import { japaneseInventoryAssemblyOpen } from "./japanese/bookInventory.js";
import { japaneseSeatingFor } from "./japanese/japaneseSeating.js";

export interface CatalogPreviewLabels {
  code: string;
  position: [number, number, number];
}

export interface CatalogJointPreview {
  mesh: MeshData;
  labels: CatalogPreviewLabels[];
  jointTypeId: string;
}

export type { Vec3, CatalogOpenAxis };
export { meshHasAngledFaces, meshCentroid };

/** Assembly open axis for a catalog joint (book inventory, else axial +X). */
export function catalogOpenAxisFor(jointTypeId: string): CatalogOpenAxis {
  if (jointTypeId === "european-shoulder" || jointTypeId === "european-through-dovetail") {
    return "drop";
  }
  return japaneseSeatingFor(jointTypeId)?.seat ?? japaneseInventoryAssemblyOpen(jointTypeId) ?? "x";
}

/**
 * Build a millimetre-faithful preview: male protrusion + female with matching cut.
 * openRatio plays the assembly path: seated at 0, fully apart at 1.
 */
export function buildCatalogJointPreview(
  layout: AdaptedJointLayout,
  openRatio = 0,
): CatalogJointPreview {
  const solids = solidsForLayout(layout);
  const path = catalogAssemblyPathFor(layout.jointTypeId, layout);
  const buffers = emptyBuffers();
  const labels: CatalogPreviewLabels[] = [];

  for (const solid of solids) {
    setBufferTimberColors(buffers, solid.timber);
    const open = catalogPieceOffsetScene(path, solid.timber, openRatio);
    solid.draw(buffers, open);
    labels.push({
      code: `T-${String(solid.timber + 1).padStart(2, "0")}`,
      position: [
        solid.labelAt[0] + open[0],
        solid.labelAt[1] + open[1],
        solid.labelAt[2] + open[2],
      ],
    });
  }

  return {
    mesh: toMeshData(buffers),
    labels,
    jointTypeId: layout.jointTypeId,
  };
}

/** Empty line geometry when catalog preview is active (filled solids carry the form). */
export function emptyCatalogLineGeometry(): LineGeometry {
  return {
    outlines: new Float32Array(0),
    endHatch: new Float32Array(0),
    openConnectors: new Float32Array(0),
    arrows: [],
  };
}

/** Distance between timber-0 and timber-1 label anchors (open/close test helper). */
export function catalogPieceSeparation(layout: AdaptedJointLayout, openRatio: number): number {
  const preview = buildCatalogJointPreview(layout, openRatio);
  const a = preview.labels.find((l) => l.code === "T-01");
  const b = preview.labels.find((l) => l.code === "T-02");
  if (!a || !b) return 0;
  return Math.hypot(
    a.position[0] - b.position[0],
    a.position[1] - b.position[1],
    a.position[2] - b.position[2],
  );
}
