/**
 * Every implemented catalog joint must show both pieces with mating cuts,
 * open/close must separate them, and angled joints must include non-axis faces.
 */
import { beforeEach, describe, expect, it } from "vitest";
import {
  HostSession,
  adaptJointToStock,
  buildCatalogJointPreview,
  catalogOpenAxisFor,
  catalogPieceSeparation,
  listJoineryCatalog,
  ariHozoDims,
  meshHasAngledFaces,
  resetJoineryRegistryForTests,
  timberBodyColor,
} from "../src/core/index.js";

beforeEach(() => {
  resetJoineryRegistryForTests();
});

const ANGLED_IDS = new Set([
  "european-through-dovetail",
  "european-scarf",
  "european-shoulder",
  "jp-koshikake-kamatsugi",
  "jp-saoshachi-tsugi",
  "jp-ari-hozo-sashi",
  "jp-okkake-daisen-tsugi",
  "jp-kanawa-tsugi",
  "jp-ari-kake",
]);

/** Use each joint's legal minimum section (Sumiyoshi often 105 mm). */
function stockSizeFor(id: string, minStockMm?: number): number {
  if (
    minStockMm == null &&
    (id === "jp-okkake-daisen-tsugi" ||
      id === "jp-kanawa-tsugi" ||
      id === "jp-ari-kake" ||
      id === "jp-koshikake-kamatsugi")
  ) {
    return 110;
  }
  return Math.max(minStockMm ?? 60, 60);
}

function stockFor(memberCount: number, size = 60) {
  const roles =
    memberCount >= 3
      ? (["x-bar", "y-bar", "z-bar"] as const)
      : (["male", "female"] as const);
  return roles.slice(0, memberCount).map((role, i) => ({
    id: `s${i}`,
    widthMm: size,
    thicknessMm: size,
    lengthMm: Math.max(400, size * 4),
    role,
  }));
}

describe("catalog joint representation", () => {
  const implemented = listJoineryCatalog().filter(
    (j) => j.status === "implemented" && j.id !== "tsugite-voxel",
  );

  it("lists several implemented parametric joints to prove", () => {
    expect(implemented.length).toBeGreaterThanOrEqual(10);
  });

  for (const meta of implemented) {
    describe(meta.id, () => {
      it("builds a mesh with a label per member", () => {
        const layout = adaptJointToStock(meta.id, {
          stock: stockFor(meta.memberCount, stockSizeFor(meta.id, meta.minStockMm)),
        });
        expect(layout.issues ?? []).toEqual([]);
        const preview = buildCatalogJointPreview(layout, 0);
        expect(preview.mesh.positions.length).toBeGreaterThan(36);
        expect(preview.mesh.indices.length).toBeGreaterThan(12);
        expect(preview.labels.length).toBeGreaterThanOrEqual(meta.memberCount);
        for (let i = 0; i < meta.memberCount; i++) {
          expect(preview.labels.some((l) => l.code === `T-0${i + 1}`)).toBe(true);
        }
      });

      it("opens so mating pieces separate farther than when closed", () => {
        const layout = adaptJointToStock(meta.id, {
          stock: stockFor(meta.memberCount, stockSizeFor(meta.id, meta.minStockMm)),
        });
        const axis = catalogOpenAxisFor(meta.id);
        const closed = buildCatalogJointPreview(layout, 0);
        const open = buildCatalogJointPreview(layout, 1);
        if (axis === "drop") {
          const d =
            Math.abs(open.labels[0]!.position[1]! - open.labels[1]!.position[1]!) -
            Math.abs(closed.labels[0]!.position[1]! - closed.labels[1]!.position[1]!);
          expect(d).toBeGreaterThan(2);
        } else {
          expect(catalogPieceSeparation(layout, 1)).toBeGreaterThan(
            catalogPieceSeparation(layout, 0) + 0.5,
          );
        }
      });

      it("host applyCatalogJoint shows this joint and openJoint moves pieces", () => {
        const host = new HostSession();
        const result = host.applyCatalogJoint(meta.id);
        expect(result.ok).toBe(true);
        expect(host.getViewState().catalogJointId).toBe(meta.id);
        // Catalog apply opens for readability; close first, then open to prove separation.
        host.setView({ openJoint: false, openRatio: 0 });
        const closed = host.getTimberLabelAnchors();
        expect(closed.length).toBeGreaterThanOrEqual(2);
        host.setView({ openJoint: true, openRatio: 1 });
        const opened = host.getTimberLabelAnchors();
        const axis = catalogOpenAxisFor(meta.id);
        if (axis === "drop") {
          const d =
            Math.abs(opened[0]!.position[1]! - opened[1]!.position[1]!) -
            Math.abs(closed[0]!.position[1]! - closed[1]!.position[1]!);
          expect(d).toBeGreaterThan(2);
        } else {
          const d0 = Math.hypot(
            closed[0]!.position[0] - closed[1]!.position[0],
            closed[0]!.position[1] - closed[1]!.position[1],
            closed[0]!.position[2] - closed[1]!.position[2],
          );
          const d1 = Math.hypot(
            opened[0]!.position[0] - opened[1]!.position[0],
            opened[0]!.position[1] - opened[1]!.position[1],
            opened[0]!.position[2] - opened[1]!.position[2],
          );
          expect(d1).toBeGreaterThan(d0 + 0.5);
        }
      });

      if (ANGLED_IDS.has(meta.id)) {
        it("includes angled (non-axis-aligned) faces for slopes", () => {
          const layout = adaptJointToStock(meta.id, {
            stock: stockFor(meta.memberCount, stockSizeFor(meta.id)),
          });
          const preview = buildCatalogJointPreview(layout, 0);
          expect(meshHasAngledFaces(preview.mesh)).toBe(true);
        });
      }
    });
  }

  it("mortise counterpart has a pocket: female uses more than one solid block", () => {
    const layout = adaptJointToStock("european-mortise-tenon", { stock: stockFor(2) });
    const closed = buildCatalogJointPreview(layout, 0);
    // Female cheeks + web ⇒ denser mesh than a single box (36 verts)
    expect(closed.mesh.positions.length / 3).toBeGreaterThan(48);
  });

  it("koshikake female pocket differs from a plain butt: more vertices than two boxes", () => {
    const layout = adaptJointToStock("jp-koshikake-kamatsugi", {
      stock: stockFor(2, stockSizeFor("jp-koshikake-kamatsugi")),
    });
    const preview = buildCatalogJointPreview(layout, 0);
    expect(preview.mesh.positions.length / 3).toBeGreaterThan(80);
    expect(meshHasAngledFaces(preview.mesh)).toBe(true);
  });

  it("Japanese joints open along their assembly axis, not always along the beam", () => {
    expect(catalogOpenAxisFor("jp-ari-kake")).toBe("drop");
    expect(catalogOpenAxisFor("jp-koshikake-kamatsugi")).toBe("drop");
    expect(catalogOpenAxisFor("jp-okkake-daisen-tsugi")).toBe("drop");
    expect(catalogOpenAxisFor("jp-kanawa-tsugi")).toBe("drop");
    expect(catalogOpenAxisFor("jp-saoshachi-tsugi")).toBe("y");
    expect(catalogOpenAxisFor("jp-ari-hozo-sashi")).toBe("drop");
    expect(catalogOpenAxisFor("jp-igeta-shikuchi")).toBe("explode3");
    expect(catalogOpenAxisFor("jp-sanpou-shikuchi")).toBe("explode3");
    expect(catalogOpenAxisFor("european-mortise-tenon")).toBe("x");

    const koshikake = adaptJointToStock("jp-koshikake-kamatsugi", {
      stock: stockFor(2, stockSizeFor("jp-koshikake-kamatsugi")),
    });
    const closed = buildCatalogJointPreview(koshikake, 0);
    const open = buildCatalogJointPreview(koshikake, 1);
    // Drop: male rises on Z; X stays put (not an axial slide out of the seat).
    expect(open.labels[0]!.position[1]).toBeGreaterThan(closed.labels[0]!.position[1] + 2);
    expect(open.labels[1]!.position[1]).toBeLessThan(closed.labels[1]!.position[1] - 0.5);
    expect(Math.abs(open.labels[0]!.position[0] - closed.labels[0]!.position[0])).toBeLessThan(0.05);

    const igeta = adaptJointToStock("jp-igeta-shikuchi", { stock: stockFor(3, 60) });
    const igClosed = buildCatalogJointPreview(igeta, 0);
    const igOpen = buildCatalogJointPreview(igeta, 1);
    expect(igOpen.labels[0]!.position[0]).toBeLessThan(igClosed.labels[0]!.position[0] - 0.5);
    expect(igOpen.labels[1]!.position[1]).toBeGreaterThan(igClosed.labels[1]!.position[1] + 0.5);
    expect(igOpen.labels[2]!.position[2]).toBeGreaterThan(igClosed.labels[2]!.position[2] + 0.5);
  });

  it("ari-hozo drops the wider tip into a socket open on top", () => {
    const layout = adaptJointToStock("jp-ari-hozo-sashi", { stock: stockFor(2, 60) });
    const dims = ariHozoDims(layout);
    expect(dims.tipWidthMm).toBeGreaterThan(dims.rootWidthMm + 10);
    const closed = buildCatalogJointPreview(layout, 0);
    const open = buildCatalogJointPreview(layout, 1);
    const scene = 3 / 60;
    const tipHalf = (dims.tipWidthMm / 2) * scene;
    const tenonHalfH = (dims.tenonHeightMm / 2) * scene;
    const tenonLen = dims.tenonLengthMm * scene;
    const post = timberBodyColor(1);
    let slotBlocked = 0;
    for (let i = 0; i < closed.mesh.positions.length; i += 3) {
      const color = [closed.mesh.colors[i]!, closed.mesh.colors[i + 1]!, closed.mesh.colors[i + 2]!];
      if (!color.every((v, j) => Math.abs(v - post[j]!) < 0.08)) continue;
      const x = closed.mesh.positions[i]!;
      const y = closed.mesh.positions[i + 1]!;
      const z = closed.mesh.positions[i + 2]!;
      if (x > 0.02 && x < tenonLen - 0.02 && y > tenonHalfH + 0.02 && Math.abs(z) < tipHalf - 0.02) {
        slotBlocked += 1;
      }
    }
    expect(slotBlocked).toBe(0);
    // Drop: male rises on viewer Y; X stays put. A straight slide would drive the tip into the neck.
    expect(open.labels[0]!.position[1]).toBeGreaterThan(closed.labels[0]!.position[1] + 2);
    expect(Math.abs(open.labels[0]!.position[0] - closed.labels[0]!.position[0])).toBeLessThan(0.05);
    expect(meshHasAngledFaces(open.mesh)).toBe(true);
    const host = new HostSession();
    expect(host.applyCatalogJoint("jp-ari-hozo-sashi").ok).toBe(true);
    expect(host.getViewState().openRatio).toBeGreaterThan(0.5);
    expect(host.getJointAssemblyPath().steps[0]?.note).toBe("Lift the male off the open seat.");
  });

  it("catalog meshes paint each timber a different wood tone", () => {
    const layout = adaptJointToStock("jp-ari-kake", {
      stock: stockFor(2, stockSizeFor("jp-ari-kake")),
    });
    const mesh = buildCatalogJointPreview(layout, 0.85).mesh;
    const t0 = timberBodyColor(0);
    const t1 = timberBodyColor(1);
    let near0 = 0;
    let near1 = 0;
    for (let i = 0; i < mesh.colors.length; i += 3) {
      const c = [mesh.colors[i]!, mesh.colors[i + 1]!, mesh.colors[i + 2]!];
      if (c.every((v, j) => Math.abs(v - t0[j]!) < 0.08)) near0++;
      if (c.every((v, j) => Math.abs(v - t1[j]!) < 0.08)) near1++;
    }
    expect(near0).toBeGreaterThan(10);
    expect(near1).toBeGreaterThan(10);
  });

  it("ari-kake drops the male on viewer Y and keeps a tip dovetail flare", () => {
    const layout = adaptJointToStock("jp-ari-kake", {
      stock: stockFor(2, stockSizeFor("jp-ari-kake")),
    });
    const p = layout.resolvedParamsMm;
    expect(p.stepLengthMm! + p.dovetailLengthMm!).toBe(p.overlapMm);
    const closed = buildCatalogJointPreview(layout, 0);
    const open = buildCatalogJointPreview(layout, 1);
    // Vertical drop: male rises, female eases down; X stays put (lift on viewer Y).
    expect(open.labels[0]!.position[1]).toBeGreaterThan(closed.labels[0]!.position[1] + 2);
    expect(open.labels[1]!.position[1]).toBeLessThan(closed.labels[1]!.position[1] - 0.5);
    expect(Math.abs(open.labels[0]!.position[0] - closed.labels[0]!.position[0])).toBeLessThan(0.05);
    expect(meshHasAngledFaces(open.mesh)).toBe(true);
  });
});
