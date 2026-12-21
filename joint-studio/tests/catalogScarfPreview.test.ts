/**
 * Closed scarf splices read as one beam: lap faces point out, and the
 * rabbet cheeks fill the section. A hollow splice is the class of failure.
 */
import { beforeEach, describe, expect, it } from "vitest";
import {
  adaptJointToStock,
  buildCatalogJointPreview,
  resetJoineryRegistryForTests,
} from "../src/core/index.js";

beforeEach(() => {
  resetJoineryRegistryForTests();
});

function stock105() {
  return (["male", "female"] as const).map((role, i) => ({
    id: `s${i}`,
    widthMm: 105,
    thicknessMm: 105,
    lengthMm: 420,
    role,
  }));
}

function hitCount(
  mesh: { positions: Float32Array; indices: Uint32Array },
  px: number,
  py: number,
  pz: number,
): number {
  let hits = 0;
  for (let i = 0; i < mesh.indices.length; i += 3) {
    const ia = mesh.indices[i]! * 3;
    const ib = mesh.indices[i + 1]! * 3;
    const ic = mesh.indices[i + 2]! * 3;
    const ax = mesh.positions[ia]!;
    const ay = mesh.positions[ia + 1]!;
    const az = mesh.positions[ia + 2]!;
    const e1x = mesh.positions[ib]! - ax;
    const e1y = mesh.positions[ib + 1]! - ay;
    const e1z = mesh.positions[ib + 2]! - az;
    const e2x = mesh.positions[ic]! - ax;
    const e2y = mesh.positions[ic + 1]! - ay;
    const e2z = mesh.positions[ic + 2]! - az;
    const px_ = -e2y;
    const py_ = e2x;
    const det = e1x * px_ + e1y * py_;
    if (Math.abs(det) < 1e-8) continue;
    const inv = 1 / det;
    const tvx = px - ax;
    const tvy = py - ay;
    const tvz = pz - az;
    const u = (tvx * px_ + tvy * py_) * inv;
    if (u < 0 || u > 1) continue;
    const qx = tvy * e1z - tvz * e1y;
    const qy = tvz * e1x - tvx * e1z;
    const qz = tvx * e1y - tvy * e1x;
    const v = qz * inv;
    if (v < 0 || u + v > 1) continue;
    const dist = (e2x * qx + e2y * qy + e2z * qz) * inv;
    if (dist > 1e-8) hits++;
  }
  return hits;
}

function cheekHoleCount(jointTypeId: string): number {
  const layout = adaptJointToStock(jointTypeId, { stock: stock105() });
  expect(layout.issues ?? []).toEqual([]);
  const mesh = buildCatalogJointPreview(layout, 0).mesh;
  const scene = 3 / 60;
  const halfT = ((layout.resolvedParamsMm.thicknessMm ?? 105) * scene) / 2;
  const spliceHalf = ((layout.resolvedParamsMm.spliceLengthMm ?? 356) * scene) / 2;
  const z = halfT * 0.7;
  let holes = 0;
  for (let x = -spliceHalf + 0.12; x <= spliceHalf - 0.12; x += 0.28) {
    for (let y = -halfT + 0.18; y <= halfT - 0.18; y += 0.28) {
      if (hitCount(mesh, x, y, z) % 2 === 0) holes++;
    }
  }
  return holes;
}

function inwardSpliceSkinCount(jointTypeId: string): number {
  const layout = adaptJointToStock(jointTypeId, { stock: stock105() });
  const mesh = buildCatalogJointPreview(layout, 0).mesh;
  const scene = 3 / 60;
  const halfT = ((layout.resolvedParamsMm.thicknessMm ?? 105) * scene) / 2;
  const spliceHalf = ((layout.resolvedParamsMm.spliceLengthMm ?? 356) * scene) / 2;
  let inward = 0;
  for (let i = 0; i < mesh.indices.length; i += 3) {
    const ia = mesh.indices[i]! * 3;
    const ib = mesh.indices[i + 1]! * 3;
    const ic = mesh.indices[i + 2]! * 3;
    const my = (mesh.positions[ia + 1]! + mesh.positions[ib + 1]! + mesh.positions[ic + 1]!) / 3;
    const mx = (mesh.positions[ia]! + mesh.positions[ib]! + mesh.positions[ic]!) / 3;
    if (Math.abs(mx) > spliceHalf - 0.15) continue;
    const ny = mesh.normals[ia + 1]!;
    if (my > halfT * 0.85 && ny < -0.6) inward++;
    if (my < -halfT * 0.85 && ny > 0.6) inward++;
  }
  return inward;
}

describe("closed scarf splices fill the beam", () => {
  for (const jointTypeId of ["jp-okkake-daisen-tsugi", "jp-kanawa-tsugi"] as const) {
    it(`${jointTypeId} fills the splice cheeks, including the start rabbet`, () => {
      expect(cheekHoleCount(jointTypeId)).toBe(0);
    });

    it(`${jointTypeId} keeps the splice skin facing out`, () => {
      expect(inwardSpliceSkinCount(jointTypeId)).toBe(0);
    });
  }
});
