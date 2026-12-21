import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { HostSession, resetJoineryRegistryForTests } from "../src/core/index.js";

const samplesDir = join(dirname(fileURLToPath(import.meta.url)), "../public/samples");

describe("catalog joint selection after joineryStyleGallery cold start", () => {
  it("switches from a loaded voxel joint to European and Japanese catalog joints and back", () => {
    // Cold start: JoineryCatalog mounts and calls joineryStyleGallery() before any applyCatalogJoint().
    resetJoineryRegistryForTests();

    const host = new HostSession();
    host.importTsu(readFileSync(join(samplesDir, "L_1.tsu"), "utf8"), "L_1");
    expect(host.getStudioJointTitle()).toBe("L_1");
    const voxelVerts = host.getMesh().positions.length;
    expect(voxelVerts).toBeGreaterThan(0);

    const sections = host.joineryStyleGallery();
    const european = sections.find((s) => s.style === "european")?.types ?? [];
    const japanese = sections.find((s) => s.style === "japanese")?.types ?? [];
    expect(european.length).toBeGreaterThan(0);
    expect(japanese.length).toBeGreaterThan(0);

    // Select European Bridle (exact scenario from bug report)
    const bridle = european.find((t) => t.nameEn.toLowerCase().includes("bridle")) ?? european[0]!;
    const euResult = host.applyCatalogJoint(bridle.id);
    expect(euResult.ok).toBe(true);
    expect(host.catalogJointActive()).toBe(true);
    expect(host.getViewState().catalogJointId).toBe(bridle.id);
    expect(host.getStudioJointTitle()).toBe(bridle.nameEn);
    const bridleMesh = host.getMesh();
    expect(bridleMesh.positions.length).toBeGreaterThan(0);
    expect(bridleMesh.positions.length).not.toBe(voxelVerts);

    // Verify open/close slider moves the catalog joint
    host.setJointOpen(0);
    const closedPos = Array.from(host.getMesh().positions.slice(0, 12));
    host.setJointOpen(1);
    const openPos = Array.from(host.getMesh().positions.slice(0, 12));
    expect(openPos).not.toEqual(closedPos);

    // Select a Japanese catalog joint
    const koshikake = japanese.find((t) => t.id === "jp-koshikake-kamatsugi") ?? japanese[0]!;
    const jpResult = host.applyCatalogJoint(koshikake.id);
    expect(jpResult.ok).toBe(true);
    expect(host.catalogJointActive()).toBe(true);
    expect(host.getViewState().catalogJointId).toBe(koshikake.id);
    expect(host.getStudioJointTitle()).toBe(koshikake.nameEn);
    expect(host.getMesh().positions.length).toBeGreaterThan(0);

    // Every European and Japanese implemented joint applies cleanly
    for (const item of [...european, ...japanese]) {
      const res = host.applyCatalogJoint(item.id);
      expect(res.ok, `Expected ${item.id} to apply cleanly`).toBe(true);
      expect(host.getViewState().catalogJointId).toBe(item.id);
      expect(host.getStudioJointTitle()).toBe(item.nameEn);
      expect(host.getMesh().positions.length).toBeGreaterThan(0);
    }

    // Switch back to voxel joint
    const back = host.applyCatalogJoint("tsugite-voxel");
    expect(back.ok).toBe(true);
    expect(host.catalogJointActive()).toBe(false);
    expect(host.getViewState().catalogJointId).toBeNull();
    expect(host.getStudioJointTitle()).toBe("L_1");
    expect(host.getMesh().positions.length).toBe(voxelVerts);
  });
});
