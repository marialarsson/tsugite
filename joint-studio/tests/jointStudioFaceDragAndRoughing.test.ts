import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  HostSession,
  cloneHfs,
} from "../src/core/index.js";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "../public/samples");
const load = (name: string) => readFileSync(join(repoRoot, name), "utf8");

describe("joint studio face drag (epic 15)", () => {
  it("drags one face on test_joint.tsu and evaluate still returns", () => {
    const host = new HostSession();
    host.importTsu(load("test_joint.tsu"), "test_joint");
    const before = host.getJointParams();
    const field = 0;
    const face: [number, number] = [0, 0];
    const beforeH = before.heightFields[field][face[0]][face[1]];
    const snapshot = cloneHfs(before.heightFields);
    const nextH = Math.min(before.resolution, beforeH + 1);

    host.editFaces({
      faces: [face],
      height: nextH,
      timberIndex: field + 1,
      faceDir: 1,
    });

    const after = host.getJointParams();
    expect(after.heightFields[field][face[0]][face[1]]).toBe(nextH);
    // Only that face (and monotonic propagation on the same column) may change.
    for (let i = 0; i < after.resolution; i++) {
      for (let j = 0; j < after.resolution; j++) {
        if (i === face[0] && j === face[1]) continue;
        expect(after.heightFields[field][i][j]).toBe(snapshot[field][i][j]);
      }
    }
    const evaluation = host.evaluate();
    expect(evaluation).toBeTruthy();
    expect(typeof evaluation.valid).toBe("boolean");
  });

  it("leaves the assembly unchanged on an empty face drag", () => {
    const host = new HostSession();
    host.importTsu(load("test_joint.tsu"), "test_joint");
    const before = JSON.stringify(host.getJointParams().heightFields);
    host.editFaces({
      faces: [],
      height: 2,
      timberIndex: 1,
      faceDir: 1,
    });
    expect(JSON.stringify(host.getJointParams().heightFields)).toBe(before);
  });

  it("leaves the assembly unchanged when height is already the face value", () => {
    const host = new HostSession();
    host.importTsu(load("test_joint.tsu"), "test_joint");
    const params = host.getJointParams();
    const h = params.heightFields[0][0][0];
    const before = JSON.stringify(params.heightFields);
    host.editFaces({
      faces: [[0, 0]],
      height: h,
      timberIndex: 1,
      faceDir: 1,
    });
    expect(JSON.stringify(host.getJointParams().heightFields)).toBe(before);
  });
});

describe("joint studio roughing before finish (epic 15)", () => {
  it("emits a roughing pass before the finish outline for each timber", () => {
    const host = new HostSession();
    host.importTsu(load("test_joint.tsu"), "test_joint");
    const paths = host.getToolpaths();
    expect(paths.length).toBeGreaterThanOrEqual(2);
    for (const path of paths) {
      expect(path.vertices.length).toBeGreaterThan(0);
      const firstRough = path.vertices.findIndex((v) => v.pass === "rough");
      const firstFinish = path.vertices.findIndex((v) => v.pass === "finish");
      expect(firstRough).toBeGreaterThanOrEqual(0);
      expect(firstFinish).toBeGreaterThanOrEqual(0);
      expect(firstRough).toBeLessThan(firstFinish);
      // No finish vertex may appear before the first rough on that timber.
      expect(path.vertices.slice(0, firstFinish).every((v) => v.pass === "rough")).toBe(true);
    }
  });

  it("still exports GRBL, Roland, and ShopBot dialects", () => {
    const host = new HostSession();
    host.importTsu(load("test_joint.tsu"), "test_joint");
    const gcode = host.exportCnc("grbl-gcode");
    expect(gcode.extension).toBe("gcode");
    expect(Object.keys(gcode.files).length).toBeGreaterThanOrEqual(2);
    expect(gcode.files.A).toMatch(/G0 |G1 /);
    const nc = host.exportCnc("roland-nc");
    expect(nc.extension).toBe("nc");
    expect(nc.files.A).toMatch(/G0 |G1 /);
    const sbp = host.exportCnc("shopbot-sbp");
    expect(sbp.extension).toBe("sbp");
    expect(sbp.files.A).toMatch(/J3,|M3,/);
  });
});

