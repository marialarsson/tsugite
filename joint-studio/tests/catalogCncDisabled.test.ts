import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { HostSession } from "../src/core/index.js";

const samples = join(dirname(fileURLToPath(import.meta.url)), "../public/samples");

describe("voxel CNC is off while a catalog joint is shown", () => {
  for (const id of ["european-through-dovetail", "jp-ari-kake"]) {
    it(`${id}: no toolpaths, no preview, no export; voxel restores them`, () => {
      const host = new HostSession();
      host.importTsu(readFileSync(join(samples, "test_joint.tsu"), "utf8"), "test_joint");
      expect(host.getToolpaths().length).toBeGreaterThan(0);
      expect(host.getToolpathPreview().length).toBeGreaterThan(0);

      expect(host.applyCatalogJoint(id).ok).toBe(true);
      expect(host.getToolpaths()).toEqual([]);
      expect(host.getToolpathPreview()).toEqual([]);
      expect(Object.keys(host.exportCnc().files)).toEqual([]);

      expect(host.applyCatalogJoint("tsugite-voxel").ok).toBe(true);
      expect(host.getToolpaths().length).toBeGreaterThan(0);
      expect(host.getToolpathPreview().length).toBeGreaterThan(0);
      expect(Object.keys(host.exportCnc().files).length).toBeGreaterThan(0);
    });
  }
});
