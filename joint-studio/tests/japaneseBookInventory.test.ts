import { beforeEach, describe, expect, it } from "vitest";
import {
  HostSession,
  JAPANESE_BOOK_INVENTORY,
  bookInventoryById,
  catalogOpenAxisFor,
  japaneseInventoryAssemblyOpen,
  listJoineryCatalog,
  resetJoineryRegistryForTests,
} from "../src/core/index.js";

beforeEach(() => {
  resetJoineryRegistryForTests();
});

describe("Japanese book inventory", () => {
  it("lists every Sumiyoshi / Sato / lestrrat joint once with an assembly open axis", () => {
    expect(JAPANESE_BOOK_INVENTORY.length).toBeGreaterThanOrEqual(60);
    const ids = JAPANESE_BOOK_INVENTORY.map((e) => e.id);
    expect(new Set(ids).size).toBe(ids.length);
    for (const entry of JAPANESE_BOOK_INVENTORY) {
      expect(["x", "y", "drop", "explode3"]).toContain(entry.assemblyOpen);
      expect(entry.assemblyNote.length).toBeGreaterThan(10);
      expect(entry.refs.length).toBeGreaterThan(0);
      expect(japaneseInventoryAssemblyOpen(entry.id)).toBe(entry.assemblyOpen);
      expect(catalogOpenAxisFor(entry.id)).toBe(entry.assemblyOpen);
    }
  });

  it("registers implemented catalog cards for the full inventory", () => {
    const jp = listJoineryCatalog({ family: "japanese-parametric" });
    const byId = new Map(jp.map((j) => [j.id, j]));
    expect(jp.length).toBe(JAPANESE_BOOK_INVENTORY.length);
    expect(JAPANESE_BOOK_INVENTORY.every((e) => e.implemented)).toBe(true);
    expect(jp.every((j) => j.status === "implemented")).toBe(true);
    for (const entry of JAPANESE_BOOK_INVENTORY) {
      const meta = byId.get(entry.id);
      expect(meta, entry.id).toBeTruthy();
      expect(meta!.status).toBe("implemented");
      expect(meta!.assemblyOpen).toBe(entry.assemblyOpen);
      expect(meta!.assemblyNote).toBe(entry.assemblyNote);
      expect(meta!.nameEn).toBe(entry.nameEn);
    }
  });

  it("applyCatalogJoint loads a former planned Sato splice", () => {
    const host = new HostSession();
    expect(bookInventoryById("jp-sato-shachi-tsugi")?.implemented).toBe(true);
    const result = host.applyCatalogJoint("jp-sato-shachi-tsugi");
    expect(result.ok).toBe(true);
    expect(host.getViewState().catalogJointId).toBe("jp-sato-shachi-tsugi");
  });

  it("uses drop open for Sumiyoshi half-lap splices and axial for Ari Hozo", () => {
    expect(catalogOpenAxisFor("jp-ari-kake")).toBe("drop");
    expect(catalogOpenAxisFor("jp-koshikake-kamatsugi")).toBe("drop");
    expect(catalogOpenAxisFor("jp-kanawa-tsugi")).toBe("drop");
    expect(catalogOpenAxisFor("jp-okkake-daisen-tsugi")).toBe("drop");
    expect(catalogOpenAxisFor("jp-ari-hozo-sashi")).toBe("drop");
    expect(catalogOpenAxisFor("jp-igeta-shikuchi")).toBe("explode3");
    expect(catalogOpenAxisFor("jp-saoshachi-tsugi")).toBe("y");
  });
});
