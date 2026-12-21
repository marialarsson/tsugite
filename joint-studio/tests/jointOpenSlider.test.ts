/**
 * A joint opens by a fraction: seated, part way, then fully apart.
 * The same fraction works for a voxel joint and a catalog joint.
 */
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { HostSession } from "../src/core/index.js";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "../public/samples");
const load = (name: string) => readFileSync(join(repoRoot, name), "utf8");

function travel(
  from: Array<{ position: [number, number, number] }>,
  to: Array<{ position: [number, number, number] }>,
): number {
  let best = 0;
  const n = Math.min(from.length, to.length);
  for (let i = 0; i < n; i++) {
    const a = from[i]!.position;
    const b = to[i]!.position;
    const d = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    if (d > best) best = d;
  }
  return best;
}

describe("joint opening slider", () => {
  it("moves a voxel joint part way between seated and fully apart", () => {
    const host = new HostSession();
    host.importTsu(load("test_joint.tsu"), "test_joint");
    host.setJointOpen(0);
    const seated = host.getTimberLabelAnchors();
    expect(host.getViewState()).toMatchObject({ openJoint: false, openRatio: 0 });

    const mid = host.setJointOpen(0.5);
    expect(mid).toEqual({ openJoint: true, openRatio: 0.5 });
    const half = host.getTimberLabelAnchors();
    const halfTravel = travel(seated, half);

    host.setJointOpen(1);
    const apart = host.getTimberLabelAnchors();
    const fullTravel = travel(seated, apart);

    expect(halfTravel).toBeGreaterThan(0);
    expect(fullTravel).toBeGreaterThan(halfTravel);
    expect(halfTravel).toBeCloseTo(fullTravel / 2, 5);
  });

  it("moves Ari kake part way along vertical drop, not along the beam", () => {
    const host = new HostSession();
    expect(host.applyCatalogJoint("jp-ari-kake").ok).toBe(true);
    host.setJointOpen(0);
    const seated = host.getTimberLabelAnchors();
    host.setJointOpen(0.5);
    const half = host.getTimberLabelAnchors();
    host.setJointOpen(1);
    const apart = host.getTimberLabelAnchors();
    expect(half[0]!.position[1]).toBeGreaterThan(seated[0]!.position[1] + 2);
    expect(half[1]!.position[1]).toBeLessThan(seated[1]!.position[1] - 0.5);
    expect(Math.abs(half[0]!.position[0] - seated[0]!.position[0])).toBeLessThan(0.05);
    const partTravel = travel(seated, half);
    const fullTravel = travel(seated, apart);
    expect(partTravel).toBeCloseTo(fullTravel / 2, 5);
  });

  it("moves a catalog joint part way along its assembly axis", () => {
    const host = new HostSession();
    expect(host.applyCatalogJoint("european-mortise-tenon").ok).toBe(true);
    host.setJointOpen(0);
    const seated = host.getTimberLabelAnchors();
    host.setJointOpen(0.4);
    const part = host.getTimberLabelAnchors();
    host.setJointOpen(1);
    const apart = host.getTimberLabelAnchors();
    const partTravel = travel(seated, part);
    const fullTravel = travel(seated, apart);
    expect(partTravel).toBeGreaterThan(0);
    expect(fullTravel).toBeGreaterThan(partTravel);
    expect(partTravel).toBeCloseTo(fullTravel * 0.4, 5);
  });

  it("snaps fully open or seated from a partial opening", () => {
    const host = new HostSession();
    host.importTsu(load("test_joint.tsu"), "test_joint");
    host.setJointOpen(0.25);
    host.toggleOpenJoint();
    expect(host.getViewState()).toMatchObject({ openJoint: false, openRatio: 0 });
    host.toggleOpenJoint();
    expect(host.getViewState()).toMatchObject({ openJoint: true, openRatio: 1 });
  });

  it("refuses an opening outside 0 to 1 and leaves the view put", () => {
    const host = new HostSession();
    host.setJointOpen(0.3);
    expect(() => host.setJointOpen(1.2)).toThrow(/0 to 1/);
    expect(() => host.setJointOpen(-0.1)).toThrow(/0 to 1/);
    expect(() => host.setJointOpen(Number.NaN)).toThrow(/0 to 1/);
    expect(host.getViewState()).toMatchObject({ openJoint: true, openRatio: 0.3 });
  });
});

