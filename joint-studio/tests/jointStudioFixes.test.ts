/**
 * Joint studio: open pieces stay on the sliding axis, shop solids mate,
 * dowel and biscuit counts follow the face, and catalog joints meet when closed.
 */
import { beforeEach, describe, expect, it } from "vitest";
import {
  adaptJointToStock,
  biscuitCentersMm,
  buildCatalogJointPreview,
  catalogOpenAxisFor,
  dowelCentersMm,
  dowelGridMm,
  lamelloBiscuitFor,
  listJoineryCatalog,
  parseTsu,
  resetJoineryRegistryForTests,
  timberBodyColor,
  timberEndColor,
  timberOpenOffsets,
} from "../src/core/index.js";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

beforeEach(() => {
  resetJoineryRegistryForTests();
});

const here = dirname(fileURLToPath(import.meta.url));

function stockSizeFor(id: string, minStockMm?: number): number {
  return Math.max(minStockMm ?? 60, id.startsWith("jp-") ? 105 : 60);
}

function stockFor(memberCount: number, size = 60, lengthMm = 400) {
  const roles =
    memberCount >= 3
      ? (["x-bar", "y-bar", "z-bar"] as const)
      : (["male", "female"] as const);
  return roles.slice(0, memberCount).map((role, i) => ({
    id: `s${i}`,
    widthMm: size,
    thicknessMm: size,
    lengthMm,
    role,
  }));
}

function vertsForTimber(mesh: { positions: Float32Array; colors: Float32Array }, timber: number) {
  const tone = timberBodyColor(timber);
  const out: Array<[number, number, number]> = [];
  for (let i = 0; i < mesh.positions.length; i += 3) {
    const c = [mesh.colors[i]!, mesh.colors[i + 1]!, mesh.colors[i + 2]!];
    if (c.every((v, j) => Math.abs(v - tone[j]!) < 0.12)) {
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

function centroid(verts: Array<[number, number, number]>): [number, number, number] {
  if (verts.length === 0) return [0, 0, 0];
  let sx = 0;
  let sy = 0;
  let sz = 0;
  for (const v of verts) {
    sx += v[0]!;
    sy += v[1]!;
    sz += v[2]!;
  }
  const n = verts.length;
  return [sx / n, sy / n, sz / n];
}

function axisSeparation(
  a: [number, number, number],
  b: [number, number, number],
  axis: 0 | 1 | 2,
): number {
  return Math.abs(a[axis]! - b[axis]!);
}

describe("joint open stays on the sliding axis", () => {
  it("moves both timbers of test_joint on the sliding axis only", () => {
    const text = readFileSync(join(here, "../public/samples/test_joint.tsu"), "utf8");
    const params = parseTsu(text);
    expect(params.slidingAxis).toBe(1);
    const offsets = timberOpenOffsets(params, 1);
    expect(offsets).toHaveLength(2);
    for (const off of offsets) {
      expect(off[0]).toBe(0);
      expect(off[2]).toBe(0);
      expect(Math.abs(off[1]!)).toBeGreaterThan(0.5);
    }
    expect(offsets[0]![1]).toBeLessThan(0);
    expect(offsets[1]![1]).toBeGreaterThan(0);
    expect(Math.abs(offsets[0]![1]!)).toBeCloseTo(Math.abs(offsets[1]![1]!), 5);
  });

  it("keeps a middle timber still when three pieces open", () => {
    const offsets = timberOpenOffsets(
      { timberCount: 3, resolution: 4, slidingAxis: 2 },
      1,
    );
    expect(offsets[1]).toEqual([0, 0, 0]);
    expect(offsets[0]![2]).toBeLessThan(0);
    expect(offsets[2]![2]).toBeGreaterThan(0);
    expect(offsets[0]![0]).toBe(0);
    expect(offsets[2]![1]).toBe(0);
  });
});

describe("dowel and biscuit counts", () => {
  it("places two dowels on a 60 mm face and more on a long edge", () => {
    expect(dowelCentersMm(60)).toHaveLength(2);
    expect(dowelCentersMm(400).length).toBeGreaterThan(2);
    expect(dowelCentersMm(20)).toHaveLength(1);
    expect(dowelGridMm(60, 60)).toHaveLength(4);
  });

  it("spaces biscuits along an edge that can hold more than one", () => {
    const biscuit = lamelloBiscuitFor(60, 400);
    expect(biscuit?.size).toBe("20");
    expect(biscuitCentersMm(400, biscuit!)).toHaveLength(4);
    expect(biscuitCentersMm(60, biscuit!)).toEqual([30]);
  });
});

describe("catalog drop-in splices open on Z", () => {
  for (const jointId of ["jp-ari-kake", "jp-koshikake-kamatsugi", "jp-okkake-daisen-tsugi"] as const) {
    it(`${jointId} seats when closed and opens vertically without a beam-wise pull`, () => {
      expect(catalogOpenAxisFor(jointId)).toBe("drop");
      const meta = listJoineryCatalog().find((j) => j.id === jointId);
      const layout = adaptJointToStock(jointId, {
        stock: stockFor(2, stockSizeFor(jointId, meta?.minStockMm)),
      });
      expect(layout.issues ?? []).toEqual([]);
      const closed = buildCatalogJointPreview(layout, 0);
      const open = buildCatalogJointPreview(layout, 1);
      const m0c = vertsForTimber(closed.mesh, 0);
      const m1c = vertsForTimber(closed.mesh, 1);
      expect(m0c.length).toBeGreaterThan(8);
      expect(m1c.length).toBeGreaterThan(8);
      expect(overlaps(bounds(m0c), bounds(m1c))).toBe(true);

      const c0c = centroid(m0c);
      const c1c = centroid(m1c);
      const c0o = centroid(vertsForTimber(open.mesh, 0));
      const c1o = centroid(vertsForTimber(open.mesh, 1));
      expect(axisSeparation(c0o, c1o, 1)).toBeGreaterThan(axisSeparation(c0c, c1c, 1) + 2);
      expect(axisSeparation(c0o, c1o, 0)).toBeCloseTo(axisSeparation(c0c, c1c, 0), 1);
      expect(open.labels[0]!.position[1]).toBeGreaterThan(closed.labels[0]!.position[1] + 2);
      expect(open.labels[1]!.position[1]).toBeLessThan(closed.labels[1]!.position[1] - 0.5);
    });
  }
});

describe("Okkake Daisen Tsugi catalog preview", () => {
  it("draws an end-to-end hooked scarf whose cuts stay inside the timber", () => {
    const layout = adaptJointToStock("jp-okkake-daisen-tsugi", {
      stock: stockFor(2, 105, 420),
    });
    expect(layout.issues ?? []).toEqual([]);
    const p = layout.resolvedParamsMm;
    const thickness = p.thicknessMm ?? 105;
    expect(p.spliceLengthMm).toBe(356);
    expect(p.quarterMm).toBe(89);
    expect(p.rabbetMm).toBe(15);
    expect(p.drawPinDiameterMm).toBe(15);
    expect(p.halfDepthMm).toBe(52.5);
    expect(p.slopeRiseMm).toBeCloseTo(17.8, 5);
    expect(p.midStepMm).toBe(37.5);
    expect(p.neckWidthMm).toBe(30);
    for (const name of [
      "rabbetMm",
      "drawPinDiameterMm",
      "halfDepthMm",
      "slopeRiseMm",
      "midStepMm",
      "neckWidthMm",
    ] as const) {
      expect(p[name]!).toBeLessThanOrEqual(thickness);
    }
    expect(p.halfDepthMm! + 0.01).toBeGreaterThanOrEqual(thickness / 2);
    expect(p.midStepMm! + p.rabbetMm!).toBeCloseTo(p.halfDepthMm!, 5);

    const scene = 3 / 60;
    const full = thickness * scene;
    const splice = (p.spliceLengthMm ?? 356) * scene;
    const closed = buildCatalogJointPreview(layout, 0);
    // Body or end-grain of this timber only. Pin end-grain sits near walnut body.
    const beamVerts = (mesh: { positions: Float32Array; colors: Float32Array }, timber: number) => {
      const body = timberBodyColor(timber);
      const end = timberEndColor(timber);
      const near = (c: number[], tone: number[]) => c.every((v, j) => Math.abs(v - tone[j]!) < 0.05);
      const out: Array<[number, number, number]> = [];
      for (let i = 0; i < mesh.positions.length; i += 3) {
        const c = [mesh.colors[i]!, mesh.colors[i + 1]!, mesh.colors[i + 2]!];
        if (near(c, body) || near(c, end)) {
          out.push([mesh.positions[i]!, mesh.positions[i + 1]!, mesh.positions[i + 2]!]);
        }
      }
      return out;
    };
    const upper = beamVerts(closed.mesh, 0);
    const lower = beamVerts(closed.mesh, 1);
    expect(overlaps(bounds(upper), bounds(lower))).toBe(true);
    expect(closed.labels.some((l) => l.code === "T-03")).toBe(true);
    expect(closed.labels.some((l) => l.code === "T-04")).toBe(true);

    // End-to-end splice: timber labels sit on the beam axis, not stacked as crossing bars.
    expect(Math.abs(closed.labels[0]!.position[0] - closed.labels[1]!.position[0])).toBeGreaterThan(
      splice,
    );
    expect(Math.abs(closed.labels[0]!.position[1] - closed.labels[1]!.position[1])).toBeLessThan(0.05);
    expect(Math.abs(closed.labels[0]!.position[2] - closed.labels[1]!.position[2])).toBeLessThan(0.05);

    const halfSplice = splice / 2;
    const inSplice = (v: [number, number, number]) =>
      v[0]! > -halfSplice + 0.25 && v[0]! < halfSplice - 0.25;
    const upperSplice = upper.filter(inSplice);
    const lowerSplice = lower.filter(inSplice);
    expect(upperSplice.length).toBeGreaterThan(8);
    expect(lowerSplice.length).toBeGreaterThan(8);
    expect(overlaps(bounds(upperSplice), bounds(lowerSplice))).toBe(true);

    const uy = bounds(upperSplice);
    const ly = bounds(lowerSplice);
    // Each half is a lap. A through-beam would keep the full section in the splice.
    expect(uy.max[1]! - uy.min[1]!).toBeLessThan(full - 0.2);
    expect(ly.max[1]! - ly.min[1]!).toBeLessThan(full - 0.2);
    expect(uy.max[1]!).toBeGreaterThan(full / 2 - 0.2);
    expect(ly.min[1]!).toBeLessThan(-full / 2 + 0.2);

    const half = full / 2 + 0.01;
    for (const v of [...upper, ...lower]) {
      expect(Math.abs(v[1]!)).toBeLessThanOrEqual(half);
      expect(Math.abs(v[2]!)).toBeLessThanOrEqual(half);
    }

    const open = buildCatalogJointPreview(layout, 0.85);
    expect(open.labels[0]!.position[1]).toBeGreaterThan(closed.labels[0]!.position[1] + 2);
    expect(Math.abs(open.labels[0]!.position[0] - closed.labels[0]!.position[0])).toBeLessThan(0.05);
    expect(Math.abs(open.labels[1]!.position[0] - closed.labels[1]!.position[0])).toBeLessThan(0.05);
    const pin = vertsForTimber(closed.mesh, 2);
    expect(pin.length).toBeGreaterThan(8);
    const beamFace = full / 2;
    for (const v of pin) {
      expect(Math.abs(v[1]!)).toBeLessThanOrEqual(beamFace + 0.002);
    }
    const openUpper = beamVerts(open.mesh, 0).filter(inSplice);
    const openLower = beamVerts(open.mesh, 1).filter(inSplice);
    const ux = bounds(openUpper);
    const lx = bounds(openLower);
    // Mating faces still point at each other: the splice runs still overlap on X.
    expect(ux.min[0]!).toBeLessThan(lx.max[0]!);
    expect(lx.min[0]!).toBeLessThan(ux.max[0]!);
  });
});

describe("catalog solids mate", () => {
  it("draws a mortise tenon at one third of the member, not a thin beam", () => {
    const layout = adaptJointToStock("european-mortise-tenon", { stock: stockFor(2) });
    expect(layout.resolvedParamsMm.memberThicknessMm).toBe(60);
    expect(layout.resolvedParamsMm.thicknessMm).toBe(20);
    const closed = buildCatalogJointPreview(layout, 0);
    const male = vertsForTimber(closed.mesh, 0);
    const tenon = male.filter((v) => v[0] > -1.2);
    const ys = tenon.map((v) => v[1]);
    const tenonHeight = Math.max(...ys) - Math.min(...ys);
    // 20 mm tenon is 1 scene unit (3/60). The member is 3 scene units.
    expect(tenonHeight).toBeGreaterThan(0.7);
    expect(tenonHeight).toBeLessThan(1.4);
    expect(overlaps(bounds(male), bounds(vertsForTimber(closed.mesh, 1)))).toBe(true);
  });

  it("cuts a shoulder housing the male can sit in", () => {
    const layout = adaptJointToStock("european-shoulder", { stock: stockFor(2) });
    const closed = buildCatalogJointPreview(layout, 0);
    expect(
      overlaps(bounds(vertsForTimber(closed.mesh, 0)), bounds(vertsForTimber(closed.mesh, 1))),
    ).toBe(true);
  });

  it("keeps a through dovetail slope across the thickness, not a long wedge", () => {
    const layout = adaptJointToStock("european-through-dovetail", { stock: stockFor(2) });
    const closed = buildCatalogJointPreview(layout, 0);
    const male = vertsForTimber(closed.mesh, 0);
    const female = vertsForTimber(closed.mesh, 1);
    const tail = male.filter((v) => v[0] > 0.2 && v[0] <= 3.2);
    const xs = male.map((v) => v[0]);
    const tailLen = Math.max(...xs);
    // Through depth is the 60 mm board: the tail ends near 3 scene units, not a long taper.
    expect(tailLen).toBeGreaterThan(2.4);
    expect(tailLen).toBeLessThan(3.4);
    const root = tail.filter((v) => v[0] < 0.45);
    const tip = tail.filter((v) => v[0] > 2.5);
    const zSpan = (verts: Array<[number, number, number]>) =>
      Math.max(...verts.map((v) => v[2]!)) - Math.min(...verts.map((v) => v[2]!));
    const ySpan = (verts: Array<[number, number, number]>) =>
      Math.max(...verts.map((v) => v[1]!)) - Math.min(...verts.map((v) => v[1]!));
    // Tail widens through the pin board and stays the board thickness.
    expect(zSpan(tip)).toBeGreaterThan(zSpan(root) + 0.3);
    expect(ySpan(tail)).toBeGreaterThan(2.4);
    expect(ySpan(tail)).toBeLessThan(3.4);
    expect(overlaps(bounds(male), bounds(female))).toBe(true);
    const socket = female.filter((v) => v[0] >= -0.05 && v[0] <= 3.05 && Math.abs(v[2]!) < 0.35);
    expect(socket.length).toBe(0);
  });

  it("seats Igeta Shikuchi as three full bars and opens each on its own axis", () => {
    const layout = adaptJointToStock("jp-igeta-shikuchi", { stock: stockFor(3, 60) });
    expect(layout.issues ?? []).toEqual([]);
    const bar = 60 * (3 / 60);
    const closed = buildCatalogJointPreview(layout, 0);
    const a = vertsForTimber(closed.mesh, 0);
    const b = vertsForTimber(closed.mesh, 1);
    const c = vertsForTimber(closed.mesh, 2);
    expect(a.length).toBeGreaterThan(8);
    expect(b.length).toBeGreaterThan(8);
    expect(c.length).toBeGreaterThan(8);
    expect(overlaps(bounds(a), bounds(b))).toBe(true);
    expect(overlaps(bounds(a), bounds(c))).toBe(true);
    expect(overlaps(bounds(b), bounds(c))).toBe(true);

    const cross = bounds(c);
    // The third member is a full bar, not a size/3 peg through a gap.
    expect(cross.max[0]! - cross.min[0]!).toBeGreaterThan(bar * 0.8);
    expect(cross.max[1]! - cross.min[1]!).toBeGreaterThan(bar * 0.8);

    const inCrossing = (verts: Array<[number, number, number]>) =>
      verts.filter((v) => Math.abs(v[0]!) <= bar / 2 + 0.05 && Math.abs(v[1]!) <= bar / 2 + 0.05 && Math.abs(v[2]!) <= bar / 2 + 0.05);
    expect(inCrossing(a).length).toBeGreaterThan(4);
    expect(inCrossing(b).length).toBeGreaterThan(4);
    expect(inCrossing(c).length).toBeGreaterThan(4);

    const open = buildCatalogJointPreview(layout, 0.85);
    expect(open.labels[0]!.position[0]).toBeLessThan(closed.labels[0]!.position[0] - 1);
    expect(open.labels[1]!.position[1]).toBeGreaterThan(closed.labels[1]!.position[1] + 1);
    expect(open.labels[2]!.position[2]).toBeGreaterThan(closed.labels[2]!.position[2] + 1);
    expect(Math.abs(open.labels[0]!.position[1] - closed.labels[0]!.position[1])).toBeLessThan(0.05);
    expect(Math.abs(open.labels[0]!.position[2] - closed.labels[0]!.position[2])).toBeLessThan(0.05);
    expect(Math.abs(open.labels[1]!.position[0] - closed.labels[1]!.position[0])).toBeLessThan(0.05);
    expect(Math.abs(open.labels[1]!.position[2] - closed.labels[1]!.position[2])).toBeLessThan(0.05);
    expect(Math.abs(open.labels[2]!.position[0] - closed.labels[2]!.position[0])).toBeLessThan(0.05);
    expect(Math.abs(open.labels[2]!.position[1] - closed.labels[2]!.position[1])).toBeLessThan(0.05);
  });

  it("seats Sanpou Shikuchi as three cuboids, not a thin peg through a gap", () => {
    const layout = adaptJointToStock("jp-sanpou-shikuchi", { stock: stockFor(3, 60) });
    const closed = buildCatalogJointPreview(layout, 0);
    const a = vertsForTimber(closed.mesh, 0);
    const b = vertsForTimber(closed.mesh, 1);
    const c = vertsForTimber(closed.mesh, 2);
    expect(overlaps(bounds(a), bounds(b))).toBe(true);
    expect(overlaps(bounds(a), bounds(c))).toBe(true);
    expect(overlaps(bounds(b), bounds(c))).toBe(true);
    const post = bounds(b);
    expect(post.max[0]! - post.min[0]!).toBeGreaterThan(2.2);
    expect(post.max[2]! - post.min[2]!).toBeGreaterThan(2.2);
  });

  it("keeps the Sanpou post as one timber with the peg-quarter housing", () => {
    const layout = adaptJointToStock("jp-sanpou-shikuchi", { stock: stockFor(3, 60) });
    const side = 60 * (3 / 60);
    const h = side / 2;
    const closed = buildCatalogJointPreview(layout, 0);
    const postClosed = vertsForTimber(closed.mesh, 1);
    const inCrossing = (verts: Array<[number, number, number]>) =>
      verts.filter(
        (v) =>
          Math.abs(v[0]!) <= h + 0.05 &&
          Math.abs(v[1]!) <= h + 0.05 &&
          Math.abs(v[2]!) <= h + 0.05,
      );
    const housing = inCrossing(postClosed);
    // Square corner of the peg quarter: a round peg of radius side/4 cannot reach it.
    expect(housing.some((v) => v[0]! >= h - 0.06 && v[2]! <= -h + 0.06)).toBe(true);
    expect(housing.some((v) => Math.abs(v[0]!) <= 0.06 && v[2]! <= -h + 0.06)).toBe(true);

    const open = buildCatalogJointPreview(layout, 0.25);
    const postOpen = vertsForTimber(open.mesh, 1);
    const slide = Math.min(...postOpen.map((v) => v[0]!)) - Math.min(...postClosed.map((v) => v[0]!));
    const openHousing = postOpen.filter(
      (v) =>
        v[0]! >= -h + slide - 0.05 &&
        v[0]! <= h + slide + 0.05 &&
        Math.abs(v[1]!) <= h + 0.05 &&
        Math.abs(v[2]!) <= h + 0.05,
    );
    expect(openHousing.some((v) => v[0]! >= h + slide - 0.06 && v[2]! <= -h + 0.06)).toBe(true);
    expect(open.labels[1]!.position[0]).toBeGreaterThan(closed.labels[1]!.position[0] + 0.4);
    expect(Math.abs(open.labels[1]!.position[1] - closed.labels[1]!.position[1])).toBeLessThan(0.05);
    expect(Math.abs(open.labels[0]!.position[0] - closed.labels[0]!.position[0])).toBeLessThan(0.05);
  });

  it("shows four dowels on a 60 mm meeting face", () => {
    const layout = adaptJointToStock("european-dowel", { stock: stockFor(2) });
    expect(layout.resolvedParamsMm.count).toBe(4);
    const closed = buildCatalogJointPreview(layout, 0);
    expect(
      overlaps(bounds(vertsForTimber(closed.mesh, 0)), bounds(vertsForTimber(closed.mesh, 1))),
    ).toBe(true);
  });

  it("lists a Lamello biscuit and places more than one on the catalog edge", () => {
    const meta = listJoineryCatalog({ style: "european" }).find((j) => j.id === "lamello-biscuit");
    expect(meta?.status).toBe("implemented");
    const layout = adaptJointToStock("lamello-biscuit", { stock: stockFor(2) });
    expect(layout.issues ?? []).toEqual([]);
    expect(layout.resolvedParamsMm.count).toBeGreaterThan(1);
    const closed = buildCatalogJointPreview(layout, 0);
    expect(closed.labels.length).toBeGreaterThanOrEqual(2);
    expect(
      overlaps(bounds(vertsForTimber(closed.mesh, 0)), bounds(vertsForTimber(closed.mesh, 1))),
    ).toBe(true);
  });

  it("seats every implemented catalog joint when closed", () => {
    const implemented = listJoineryCatalog().filter(
      (j) => j.status === "implemented" && j.id !== "tsugite-voxel",
    );
    const missed: string[] = [];
    for (const meta of implemented) {
      const size = Math.max(meta.minStockMm ?? 60, 60);
      const layout = adaptJointToStock(meta.id, {
        stock: stockFor(meta.memberCount, size, Math.max(1200, size * 8)),
      });
      if (layout.issues?.length) {
        missed.push(`${meta.id}: ${layout.issues[0]!.id}`);
        continue;
      }
      const closed = buildCatalogJointPreview(layout, 0);
      const a = vertsForTimber(closed.mesh, 0);
      const b = vertsForTimber(closed.mesh, 1);
      if (a.length < 8 || b.length < 8 || !overlaps(bounds(a), bounds(b))) {
        missed.push(meta.id);
      }
    }
    expect(missed).toEqual([]);
  });
});
