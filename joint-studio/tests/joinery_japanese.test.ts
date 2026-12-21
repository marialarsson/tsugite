import { beforeEach, describe, expect, it } from "vitest";
import {
  adaptJointToStock,
  BOOK_SOURCES,
  HostSession,
  listJoineryCatalog,
  resetJoineryRegistryForTests,
  SOURCE_LESTRRAT_JOINTS,
  type StockPiece,
} from "../src/core/index.js";

beforeEach(() => {
  resetJoineryRegistryForTests();
});

function squareBars(count: number, size = 45, length = 300): StockPiece[] {
  return Array.from({ length: count }, (_, i) => ({
    id: `stock-${i}`,
    widthMm: size,
    thicknessMm: size,
    lengthMm: length,
  }));
}

describe("Japanese joinery catalog", () => {
  it("lists implemented Japanese joints including Sumiyoshi book splices", () => {
    const all = listJoineryCatalog({ family: "japanese-parametric" });
    const ids = all.map((j) => j.id);
    expect(ids).toContain("jp-igeta-shikuchi");
    expect(ids).toContain("jp-sanpou-shikuchi");
    expect(ids).toContain("jp-saoshachi-tsugi");
    expect(ids).toContain("jp-ari-hozo-sashi");
    expect(ids).toContain("jp-koshikake-kamatsugi");
    expect(ids).toContain("jp-kanawa-tsugi");
    expect(ids).toContain("jp-ari-kake");
    expect(ids).toContain("jp-okkake-daisen-tsugi");
    expect(all.find((j) => j.id === "jp-koshikake-kamatsugi")?.status).toBe("implemented");
    expect(all.find((j) => j.id === "jp-kanawa-tsugi")?.status).toBe("implemented");
    expect(all.filter((j) => j.status === "implemented")).toHaveLength(all.length);
    expect(all.filter((j) => j.status === "planned")).toHaveLength(0);
    expect(all.find((j) => j.id === "jp-sato-shachi-tsugi")?.status).toBe("implemented");
    expect(all.find((j) => j.id === "jp-sato-shachi-tsugi")?.assemblyOpen).toBe("x");
  });

  it("credits OpenSCAD upstream and Sumiyoshi on catalog entries", () => {
    const igeta = listJoineryCatalog().find((j) => j.id === "jp-igeta-shikuchi");
    expect(igeta?.sources).toContainEqual(SOURCE_LESTRRAT_JOINTS);
    const kanawa = listJoineryCatalog().find((j) => j.id === "jp-kanawa-tsugi");
    expect(kanawa?.sources[0]?.title).toBe("Wood Joints in Classical Japanese Architecture");
    expect(BOOK_SOURCES.some((s) => s.title === kanawa?.sources[0]?.title)).toBe(true);
  });

  it("adapts igeta shikuchi finger sizes to stock cross-section", () => {
    const layout = adaptJointToStock("jp-igeta-shikuchi", { stock: squareBars(3, 60) });
    expect(layout.resolvedParamsMm.sizeMm).toBe(60);
    expect(layout.resolvedParamsMm.fingerMm).toBe(20);
    expect(layout.pieces).toHaveLength(3);
    const z = layout.pieces.find((p) => p.role === "z-bar");
    expect(z?.faces[0]?.dimensions.find((d) => d.name === "finger")?.valueMm).toBe(20);
  });

  it("adapts saoshachi tsugi male/female to different lengths", () => {
    const layout = adaptJointToStock("jp-saoshachi-tsugi", {
      stock: [
        { id: "a", widthMm: 40, thicknessMm: 40, lengthMm: 400, role: "male" },
        { id: "b", widthMm: 40, thicknessMm: 40, lengthMm: 400, role: "female" },
      ],
    });
    expect(layout.resolvedParamsMm.sizeMm).toBe(40);
    expect(layout.resolvedParamsMm.heightMm).toBe(160);
    expect(layout.resolvedParamsMm.tongueWidthMm).toBe(8);
    expect(layout.resolvedParamsMm.overlapMm).toBe(80);
    expect(layout.pieces.map((p) => p.role).sort()).toEqual(["female", "male"]);
  });

  it("scales ari top width from OpenSCAD reference (11 @ 15)", () => {
    const layout = adaptJointToStock("jp-ari-hozo-sashi", { stock: squareBars(2, 30) });
    expect(layout.resolvedParamsMm.sizeMm).toBe(30);
    expect(layout.resolvedParamsMm.ariTopWidthMm).toBe(22); // 11 * (30/15)
  });

  it("rejects too few stock pieces", () => {
    expect(() =>
      adaptJointToStock("jp-sanpou-shikuchi", { stock: squareBars(2) }),
    ).toThrow(/needs 3 stock pieces/);
  });

  it("Sumiyoshi kanawa adapts at 110 mm and refuses stock below 105 mm", () => {
    const ok = adaptJointToStock("jp-kanawa-tsugi", {
      stock: [
        { id: "a", widthMm: 110, thicknessMm: 110, lengthMm: 500, role: "male" },
        { id: "b", widthMm: 110, thicknessMm: 110, lengthMm: 500, role: "female" },
      ],
    });
    expect(ok.issues ?? []).toEqual([]);
    expect(ok.resolvedParamsMm.spliceLengthMm).toBeCloseTo((110 * 356) / 105, 3);
    const thin = adaptJointToStock("jp-kanawa-tsugi", { stock: squareBars(2, 60) });
    expect(thin.issues?.some((i) => i.id === "stock-too-thin")).toBe(true);
  });

  it("host exposes list + adapt APIs", () => {
    const host = new HostSession();
    const jp = host.listJoineryTypes({ family: "japanese-parametric", status: "implemented" });
    expect(jp.length).toBeGreaterThanOrEqual(64);
    const layout = host.adaptJoineryToStock("jp-igeta-shikuchi", {
      stock: squareBars(3, 45),
      overrides: { leewayMm: 1.2 },
    });
    expect(layout.resolvedParamsMm.leewayMm).toBe(1.2);
    expect(layout.pieces.every((p) => p.faces.length > 0)).toBe(true);
  });
});

