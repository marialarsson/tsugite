/**
 * Ari kake catalog preview: Y-up drop-in stepped dovetail.
 */
import { beforeEach, describe, expect, it } from "vitest";
import {
  adaptJointToStock,
  buildCatalogJointPreview,
  catalogOpenAxisFor,
  meshHasAngledFaces,
  resetJoineryRegistryForTests,
  timberBodyColor,
  timberEndColor,
} from "../src/core/index.js";

beforeEach(() => {
  resetJoineryRegistryForTests();
});

const SCENE = 3 / 60;

function stock105() {
  return (["male", "female"] as const).map((role, i) => ({
    id: `s${i}`,
    widthMm: 105,
    thicknessMm: 105,
    lengthMm: 420,
    role,
  }));
}

type PreviewMesh = {
  positions: Float32Array;
  colors: Float32Array;
  indices: Uint32Array;
};

function timberMatch(mesh: PreviewMesh, i: number, timber: number): boolean {
  const body = timberBodyColor(timber);
  const end = timberEndColor(timber);
  const c = [mesh.colors[i]!, mesh.colors[i + 1]!, mesh.colors[i + 2]!];
  const near = (tone: number[]) => c.every((v, j) => Math.abs(v - tone[j]!) < 0.08);
  return near(body) || near(end);
}

function centroidsForTimber(mesh: PreviewMesh, timber: number) {
  const out: Array<[number, number, number]> = [];
  for (let t = 0; t < mesh.indices.length; t += 3) {
    const ia = mesh.indices[t]! * 3;
    const ib = mesh.indices[t + 1]! * 3;
    const ic = mesh.indices[t + 2]! * 3;
    if (!timberMatch(mesh, ia, timber)) continue;
    out.push([
      (mesh.positions[ia]! + mesh.positions[ib]! + mesh.positions[ic]!) / 3,
      (mesh.positions[ia + 1]! + mesh.positions[ib + 1]! + mesh.positions[ic + 1]!) / 3,
      (mesh.positions[ia + 2]! + mesh.positions[ib + 2]! + mesh.positions[ic + 2]!) / 3,
    ]);
  }
  return out;
}

function bounds(verts: Array<[number, number, number]>) {
  const min: [number, number, number] = [Infinity, Infinity, Infinity];
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  for (const v of verts) {
    for (let a = 0; a < 3; a++) {
      min[a] = Math.min(min[a]!, v[a]!);
      max[a] = Math.max(max[a]!, v[a]!);
    }
  }
  return { min, max };
}

describe("Ari kake catalog preview", () => {
  it("cuts a Y-up half-lap and a tip socket the male can drop into", () => {
    const layout = adaptJointToStock("jp-ari-kake", { stock: stock105() });
    expect(layout.issues ?? []).toEqual([]);
    expect(catalogOpenAxisFor("jp-ari-kake")).toBe("drop");

    const p = layout.resolvedParamsMm;
    const thickness = p.thicknessMm ?? 105;
    const overlap = (p.overlapMm ?? 75) * SCENE;
    const step = (p.stepLengthMm ?? 60) * SCENE;
    const neck = (p.neckWidthMm ?? 30) * SCENE;
    const tail = (p.tailWidthMm ?? 50) * SCENE;
    const full = thickness * SCENE;
    const half = full / 2;

    const closed = buildCatalogJointPreview(layout, 0);
    const maleFaces = centroidsForTimber(closed.mesh, 0);
    const femaleFaces = centroidsForTimber(closed.mesh, 1);
    expect(meshHasAngledFaces(closed.mesh)).toBe(true);

    const inLap = (v: [number, number, number]) => v[0]! > 0.08 && v[0]! < step - 0.08;
    const maleLap = maleFaces.filter(inLap);
    const femaleLap = femaleFaces.filter(inLap);
    expect(maleLap.length).toBeGreaterThan(4);
    expect(femaleLap.length).toBeGreaterThan(4);
    const maleLapBox = bounds(maleLap);
    const femaleLapBox = bounds(femaleLap);
    // Female holds the lower seat on viewer Y; male keeps the upper shelf so lifting +Y unseats cleanly.
    expect(femaleLapBox.max[1]!).toBeLessThan(0.15);
    expect(femaleLapBox.min[1]!).toBeLessThan(-half + 0.15);
    expect(maleLapBox.min[1]!).toBeGreaterThan(-0.15);
    expect(maleLapBox.max[1]!).toBeGreaterThan(half - 0.15);
    expect(maleLapBox.max[2]! - maleLapBox.min[2]!).toBeGreaterThan(full - 0.2);

    const inTip = (v: [number, number, number]) => v[0]! > step + 0.04 && v[0]! < overlap - 0.04;
    const maleTip = maleFaces.filter((v) => inTip(v) && v[1]! > 0.08);
    const tipZ = bounds(maleTip);
    expect(tipZ.max[2]! - tipZ.min[2]!).toBeGreaterThan(neck - 0.2);
    expect(tipZ.max[2]! - tipZ.min[2]!).toBeLessThan(tail + 0.25);

    const femaleTip = femaleFaces.filter(inTip);
    const socket = femaleTip.filter(
      (v) => Math.abs(v[2]!) < neck / 2 - 0.08 && v[1]! > 0.08,
    );
    expect(socket).toEqual([]);

    const open = buildCatalogJointPreview(layout, 1);
    expect(open.labels[0]!.position[1]).toBeGreaterThan(closed.labels[0]!.position[1] + 2);
    expect(Math.abs(open.labels[0]!.position[0] - closed.labels[0]!.position[0])).toBeLessThan(0.05);
    expect(Math.abs(open.labels[0]!.position[2] - closed.labels[0]!.position[2])).toBeLessThan(0.05);
  });
});
