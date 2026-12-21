/**
 * Catalog preview validity is the seating of that catalog joint.
 * The hidden voxel joint must not decide the studio banner.
 */
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { beforeEach, describe, expect, it } from "vitest";
import {
  HostSession,
  adaptJointToStock,
  evaluateCatalogJoint,
  listJoineryCatalog,
  resetJoineryRegistryForTests,
} from "../src/core/index.js";

beforeEach(() => {
  resetJoineryRegistryForTests();
});

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "../public/samples");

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

describe("catalog joint evaluation", () => {
  it("judges a seated catalog preview valid even when the voxel joint is invalid", () => {
    const host = new HostSession();
    host.importTsu(readFileSync(join(repoRoot, "test_joint.tsu"), "utf8"), "test_joint");
    expect(host.evaluate().valid).toBe(false);

    expect(host.applyCatalogJoint("jp-sanpou-shikuchi").ok).toBe(true);
    expect(host.catalogJointActive()).toBe(true);
    expect(host.getStudioJointTitle()).toBe("Sanpou Shikuchi");
    expect(host.evaluate().valid).toBe(true);

    expect(host.applyCatalogJoint("european-mortise-tenon").ok).toBe(true);
    expect(host.evaluate().valid).toBe(true);

    host.clearCatalogJoint();
    expect(host.catalogJointActive()).toBe(false);
    expect(host.evaluate().valid).toBe(false);
  });

  it("marks every implemented catalog preview valid when it seats", () => {
    const missed: string[] = [];
    for (const meta of listJoineryCatalog().filter(
      (j) => j.status === "implemented" && j.id !== "tsugite-voxel",
    )) {
      const size = Math.max(meta.minStockMm ?? 60, 60);
      const layout = adaptJointToStock(meta.id, {
        stock: stockFor(meta.memberCount, size, Math.max(1200, size * 8)),
      });
      if (layout.issues?.length) {
        missed.push(`${meta.id}: ${layout.issues[0]!.id}`);
        continue;
      }
      if (!evaluateCatalogJoint(layout).valid) missed.push(meta.id);
    }
    expect(missed).toEqual([]);
  });

  it("refuses a catalog layout that still carries an adapt issue", () => {
    const layout = adaptJointToStock("jp-sanpou-shikuchi", { stock: stockFor(3, 60) });
    expect(evaluateCatalogJoint(layout).valid).toBe(true);
    expect(
      evaluateCatalogJoint({
        ...layout,
        issues: [{ id: "too-thin", message: "too thin" }],
      }).valid,
    ).toBe(false);
  });
});
