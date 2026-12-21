/**
 * Saoshachi Tsugi catalog preview: keyed scarf from the lestrrat ratios.
 * Closed, the shoulders meet and the tongue sits in the socket.
 * The tongue is straight, so it can leave along the beam. Opening draws the
 * stopper keys first, then pulls the tongue clear of the socket.
 */
import { beforeEach, describe, expect, it } from "vitest";
import {
  adaptJointToStock,
  buildCatalogJointPreview,
  catalogAssemblyPathFor,
  meshHasAngledFaces,
  resetJoineryRegistryForTests,
  timberBodyColor,
  timberEndColor,
} from "../src/core/index.js";

beforeEach(() => {
  resetJoineryRegistryForTests();
});

const SCENE = 3 / 60;

function stock60() {
  return (["male", "female"] as const).map((role, i) => ({
    id: `s${i}`,
    widthMm: 60,
    thicknessMm: 60,
    lengthMm: 400,
    role,
  }));
}

function timberMatch(
  mesh: { colors: Float32Array },
  i: number,
  timber: number,
): boolean {
  const body = timberBodyColor(timber);
  const end = timberEndColor(timber);
  const c = [mesh.colors[i]!, mesh.colors[i + 1]!, mesh.colors[i + 2]!];
  const near = (tone: number[]) => c.every((v, j) => Math.abs(v - tone[j]!) < 0.08);
  return near(body) || near(end);
}

function vertsForTimber(
  mesh: { positions: Float32Array; colors: Float32Array },
  timber: number,
) {
  const out: Array<[number, number, number]> = [];
  for (let i = 0; i < mesh.positions.length; i += 3) {
    if (timberMatch(mesh, i, timber)) {
      out.push([mesh.positions[i]!, mesh.positions[i + 1]!, mesh.positions[i + 2]!]);
    }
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

function labelOf(
  preview: { labels: Array<{ code: string; position: [number, number, number] }> },
  code: string,
) {
  return preview.labels.find((l) => l.code === code)!;
}

describe("Saoshachi Tsugi catalog preview", () => {
  const layout = () => adaptJointToStock("jp-saoshachi-tsugi", { stock: stock60() });

  it("meets the shoulders when closed and keeps a straight tongue that can leave the socket", () => {
    const adapted = layout();
    const size = adapted.resolvedParamsMm.sizeMm ?? 60;
    const tongue = adapted.resolvedParamsMm.tongueWidthMm ?? size / 5;
    const halfS = (size * SCENE) / 2;
    const closed = buildCatalogJointPreview(adapted, 0);
    const male = vertsForTimber(closed.mesh, 0);
    const female = vertsForTimber(closed.mesh, 1);

    const maleShoulderY = Math.max(
      ...male.filter((v) => v[0] > halfS - 0.04).map((v) => v[1]),
    );
    const femaleShoulderY = Math.min(
      ...female.filter((v) => v[0] > halfS - 0.04).map((v) => v[1]),
    );
    expect(Math.abs(maleShoulderY - femaleShoulderY)).toBeLessThan(0.06);

    const tipY = Math.max(...male.map((v) => v[1]));
    const tip = male.filter((v) => v[1] > tipY - 0.04);
    const tipWidth = Math.max(...tip.map((v) => v[0])) - Math.min(...tip.map((v) => v[0]));
    expect(tipWidth).toBeLessThan(tongue * SCENE * 1.2);
    expect(tipWidth).toBeGreaterThan(tongue * SCENE * 0.7);

    const mouth = Math.min(...female.map((v) => v[1]));
    expect(mouth).toBeLessThan(femaleShoulderY - 0.05);

    const zFloor = -halfS / 3;
    const floor = female.filter(
      (v) =>
        Math.abs(v[0]) < tongue * SCENE &&
        v[1] > femaleShoulderY + 0.1 &&
        v[1] < tipY - 0.1 &&
        v[2] < zFloor + 0.04 &&
        v[2] > -halfS - 0.04,
    );
    expect(floor.length).toBeGreaterThan(4);
    expect(meshHasAngledFaces(closed.mesh)).toBe(true);
    expect(closed.labels.map((l) => l.code)).toEqual(["T-01", "T-02", "T-03", "T-04"]);
  });

  it("draws the stopper keys first, then pulls the tongue clear of the socket", () => {
    const adapted = layout();
    const path = catalogAssemblyPathFor("jp-saoshachi-tsugi", adapted);
    expect(path.kind).toBe("sequence");
    expect(path.steps[0]?.movers).toEqual([2, 3]);

    const closed = buildCatalogJointPreview(adapted, 0);
    const keysOut = buildCatalogJointPreview(adapted, 0.2);
    expect(Math.abs(labelOf(keysOut, "T-03").position[0] - labelOf(closed, "T-03").position[0])).toBeGreaterThan(
      0.3,
    );
    expect(Math.abs(labelOf(keysOut, "T-01").position[1] - labelOf(closed, "T-01").position[1])).toBeLessThan(
      0.05,
    );

    const open = buildCatalogJointPreview(adapted, 1);
    const male = bounds(vertsForTimber(open.mesh, 0));
    const female = bounds(vertsForTimber(open.mesh, 1));
    expect(male.max[1]).toBeLessThan(female.min[1] - 0.15);
    expect(labelOf(open, "T-01").position[1]).toBeLessThan(labelOf(closed, "T-01").position[1] - 0.4);
    expect(labelOf(open, "T-02").position[1]).toBeGreaterThan(labelOf(closed, "T-02").position[1] + 0.4);
  });
});
