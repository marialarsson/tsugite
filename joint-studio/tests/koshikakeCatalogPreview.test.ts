/**
 * Koshikake Kamatsugi catalog preview: Y-up drop-in gooseneck.
 * The female keeps the half-depth seat and a pocket open on top.
 * The male gooseneck drops in from above.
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

function vertsForTimber(mesh: PreviewMesh, timber: number) {
  const out: Array<[number, number, number]> = [];
  for (let i = 0; i < mesh.positions.length; i += 3) {
    if (timberMatch(mesh, i, timber)) {
      out.push([mesh.positions[i]!, mesh.positions[i + 1]!, mesh.positions[i + 2]!]);
    }
  }
  return out;
}

/** Face centres, so a long shelf is sampled between its end corners. */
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

function overlaps(
  a: ReturnType<typeof bounds>,
  b: ReturnType<typeof bounds>,
  eps = 0.08,
): boolean {
  for (let i = 0; i < 3; i++) {
    if (a.min[i]! > b.max[i]! + eps || b.min[i]! > a.max[i]! + eps) return false;
  }
  return true;
}

describe("Koshikake Kamatsugi catalog preview", () => {
  it("cuts a Y-up seat and a matching gooseneck pocket the male can drop into", () => {
    const layout = adaptJointToStock("jp-koshikake-kamatsugi", { stock: stock105() });
    expect(layout.issues ?? []).toEqual([]);
    expect(catalogOpenAxisFor("jp-koshikake-kamatsugi")).toBe("drop");

    const p = layout.resolvedParamsMm;
    const thickness = p.thicknessMm ?? 105;
    const tip = (p.tipMm ?? 15) * SCENE;
    const mid = (p.midSegmentMm ?? 75) * SCENE;
    const flare = (p.flareLengthMm ?? 60) * SCENE;
    const neck = (p.neckWidthMm ?? 30) * SCENE;
    const head = (p.headWidthMm ?? 46) * SCENE;
    const full = thickness * SCENE;
    const half = full / 2;
    const x1 = tip;
    const x2 = tip + mid;
    const x3 = tip + mid + flare;

    const closed = buildCatalogJointPreview(layout, 0);
    const male = vertsForTimber(closed.mesh, 0);
    const female = vertsForTimber(closed.mesh, 1);
    expect(male.length).toBeGreaterThan(8);
    expect(female.length).toBeGreaterThan(8);
    expect(overlaps(bounds(male), bounds(female))).toBe(true);
    expect(meshHasAngledFaces(closed.mesh)).toBe(true);

    for (const v of [...male, ...female]) {
      expect(Math.abs(v[1]!)).toBeLessThanOrEqual(half + 0.01);
      expect(Math.abs(v[2]!)).toBeLessThanOrEqual(half + 0.01);
    }

    const maleFaces = centroidsForTimber(closed.mesh, 0);
    const femaleFaces = centroidsForTimber(closed.mesh, 1);
    const inNeck = (v: [number, number, number]) => v[0]! > x1 + 0.08 && v[0]! < x2 - 0.08;
    const maleNeck = maleFaces.filter(inNeck);
    const femaleNeck = femaleFaces.filter(inNeck);
    expect(maleNeck.length).toBeGreaterThan(4);
    expect(femaleNeck.length).toBeGreaterThan(4);

    const maleNeckBox = bounds(maleNeck);
    const femaleNeckBox = bounds(femaleNeck);
    // Male is the upper timber: the gooseneck sits above the seat, not on a lower shelf.
    expect(maleNeckBox.min[1]!).toBeGreaterThan(-0.15);
    expect(maleNeckBox.max[1]!).toBeGreaterThan(half - 0.2);
    expect(maleNeckBox.max[2]! - maleNeckBox.min[2]!).toBeGreaterThan(neck - 0.15);
    expect(maleNeckBox.max[2]! - maleNeckBox.min[2]!).toBeLessThan(neck + 0.2);
    // Female keeps the lower seat and the pocket walls, so the brown timber is a complete housing.
    expect(femaleNeckBox.min[1]!).toBeLessThan(-half + 0.15);
    expect(femaleNeckBox.max[1]!).toBeGreaterThan(half - 0.15);
    expect(femaleNeckBox.max[2]! - femaleNeckBox.min[2]!).toBeGreaterThan(full - 0.2);

    const maleNeckTongue = maleNeck.filter((v) => v[1]! > 0.08);
    const tongueZ = bounds(maleNeckTongue);
    expect(tongueZ.max[2]! - tongueZ.min[2]!).toBeGreaterThan(neck - 0.15);
    expect(tongueZ.max[2]! - tongueZ.min[2]!).toBeLessThan(neck + 0.2);
    expect(tongueZ.max[2]! - tongueZ.min[2]!).toBeLessThan(full - 0.4);

    // Female pocket is open from the top: no female wood in the neck channel.
    const pocket = femaleNeck.filter(
      (v) => Math.abs(v[2]!) < neck / 2 - 0.08 && v[1]! > 0.08,
    );
    expect(pocket).toEqual([]);
    expect(femaleNeck.some((v) => v[1]! < -half + 0.15)).toBe(true);

    const maleHead = male.filter((v) => v[0]! >= x3 - 0.02 && v[1]! > 0.08);
    const headZ = bounds(maleHead);
    expect(headZ.max[2]! - headZ.min[2]!).toBeGreaterThan(head - 0.2);
    expect(headZ.max[2]! - headZ.min[2]!).toBeGreaterThan(
      tongueZ.max[2]! - tongueZ.min[2]! + 0.2,
    );

    const closedMale = bounds(male);
    const closedFemale = bounds(female);
    expect(closedMale.max[0]!).toBeGreaterThan(x3 - 0.1);
    expect(closedFemale.min[0]!).toBeLessThan(x1 + 0.2);

    const open = buildCatalogJointPreview(layout, 1);
    expect(open.labels[0]!.position[1]).toBeGreaterThan(closed.labels[0]!.position[1] + 2);
    expect(open.labels[1]!.position[1]).toBeLessThan(closed.labels[1]!.position[1] - 0.5);
    expect(Math.abs(open.labels[0]!.position[0] - closed.labels[0]!.position[0])).toBeLessThan(0.05);
    expect(Math.abs(open.labels[0]!.position[2] - closed.labels[0]!.position[2])).toBeLessThan(0.05);

    const openMale = vertsForTimber(open.mesh, 0);
    expect(bounds(openMale).min[1]!).toBeGreaterThan(bounds(male).min[1]! + 1);
    const openMaleFaces = centroidsForTimber(open.mesh, 0);
    const openFemaleFaces = centroidsForTimber(open.mesh, 1);
    // Drop path: the gooseneck stays over its pocket, it does not slide out on Z.
    expect(overlaps(bounds(openMaleFaces.filter(inNeck)), bounds(openFemaleFaces.filter(inNeck)))).toBe(
      false,
    );
    const openNeckMale = bounds(openMaleFaces.filter(inNeck));
    const openNeckFemale = bounds(openFemaleFaces.filter(inNeck));
    expect(openNeckMale.min[0]!).toBeLessThan(openNeckFemale.max[0]!);
    expect(openNeckFemale.min[0]!).toBeLessThan(openNeckMale.max[0]!);
    expect(openNeckMale.min[2]!).toBeLessThan(openNeckFemale.max[2]!);
    expect(openNeckFemale.min[2]!).toBeLessThan(openNeckMale.max[2]!);
  });
});
