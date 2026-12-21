import { beforeEach, describe, expect, it } from "vitest";
import {
  HostSession,
  catalogAssemblyPathFor,
  catalogOpenAxisFor,
  catalogPieceOffsetScene,
  resetJoineryRegistryForTests,
} from "../src/core/index.js";
import { emptyBuffers, setBufferTimberColors } from "../src/core/joinery/catalogPreviewMesh.js";
import { solidsForLayout } from "../src/core/joinery/catalogPreviewSolids.js";

beforeEach(() => {
  resetJoineryRegistryForTests();
});

function rayHitsTri(
  ox: number, oy: number, oz: number,
  dx: number, dy: number, dz: number,
  ax: number, ay: number, az: number,
  bx: number, by: number, bz: number,
  cx: number, cy: number, cz: number,
): boolean {
  const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
  const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
  const hx = dy * e2z - dz * e2y;
  const hy = dz * e2x - dx * e2z;
  const hz = dx * e2y - dy * e2x;
  const a = e1x * hx + e1y * hy + e1z * hz;
  if (a > -1e-9 && a < 1e-9) return false;
  const f = 1 / a;
  const sx = ox - ax, sy = oy - ay, sz = oz - az;
  const u = f * (sx * hx + sy * hy + sz * hz);
  if (u < 0 || u > 1) return false;
  const qx = sy * e1z - sz * e1y;
  const qy = sz * e1x - sx * e1z;
  const qz = sx * e1y - sy * e1x;
  const v = f * (dx * qx + dy * qy + dz * qz);
  if (v < 0 || u + v > 1) return false;
  const t = f * (e2x * qx + e2y * qy + e2z * qz);
  return t > 1e-7;
}

interface SolidMesh {
  timber: number;
  pos: number[];
  idx: number[];
  minX: number; minY: number; minZ: number;
  maxX: number; maxY: number; maxZ: number;
}

function buildSolidMesh(
  solid: ReturnType<typeof solidsForLayout>[number],
  open: [number, number, number],
): SolidMesh {
  const b = emptyBuffers();
  setBufferTimberColors(b, solid.timber);
  solid.draw(b, open);
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < b.positions.length; i += 3) {
    const x = b.positions[i]!, y = b.positions[i + 1]!, z = b.positions[i + 2]!;
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  return { timber: solid.timber, pos: b.positions, idx: b.indices, minX, minY, minZ, maxX, maxY, maxZ };
}

function pointInside(m: SolidMesh, px: number, py: number, pz: number): boolean {
  if (px <= m.minX || px >= m.maxX || py <= m.minY || py >= m.maxY || pz <= m.minZ || pz >= m.maxZ) {
    return false;
  }
  const dx = 0.7314159, dy = 0.5172818, dz = 0.4449719;
  let hits = 0;
  for (let i = 0; i < m.idx.length; i += 3) {
    const ia = m.idx[i]! * 3, ib = m.idx[i + 1]! * 3, ic = m.idx[i + 2]! * 3;
    if (
      rayHitsTri(
        px, py, pz, dx, dy, dz,
        m.pos[ia]!, m.pos[ia + 1]!, m.pos[ia + 2]!,
        m.pos[ib]!, m.pos[ib + 1]!, m.pos[ib + 2]!,
        m.pos[ic]!, m.pos[ic + 1]!, m.pos[ic + 2]!,
      )
    ) {
      hits++;
    }
  }
  return (hits & 1) === 1;
}

function solidOverlapSamples(a: SolidMesh, b: SolidMesh, steps = 8): number {
  const x0 = Math.max(a.minX, b.minX), x1 = Math.min(a.maxX, b.maxX);
  const y0 = Math.max(a.minY, b.minY), y1 = Math.min(a.maxY, b.maxY);
  const z0 = Math.max(a.minZ, b.minZ), z1 = Math.min(a.maxZ, b.maxZ);
  const eps = 0.03;
  if (x1 - x0 <= eps * 2 || y1 - y0 <= eps * 2 || z1 - z0 <= eps * 2) return 0;
  let count = 0;
  for (let ix = 0; ix < steps; ix++) {
    const px = x0 + eps + ((x1 - x0 - 2 * eps) * (ix + 0.5)) / steps;
    for (let iy = 0; iy < steps; iy++) {
      const py = y0 + eps + ((y1 - y0 - 2 * eps) * (iy + 0.5)) / steps;
      for (let iz = 0; iz < steps; iz++) {
        const pz = z0 + eps + ((z1 - z0 - 2 * eps) * (iz + 0.5)) / steps;
        if (pointInside(a, px, py, pz) && pointInside(b, px, py, pz)) count++;
      }
    }
  }
  return count;
}

describe("catalog joint opening paths are collision-free", () => {
  it("opens European Through dovetail perpendicular to the dovetail flare (drop axis), never axially", () => {
    expect(catalogOpenAxisFor("european-through-dovetail")).toBe("drop");
    const host = new HostSession();
    const res = host.applyCatalogJoint("european-through-dovetail");
    expect(res.ok).toBe(true);
    const path = catalogAssemblyPathFor("european-through-dovetail", res.layout);
    const solids = solidsForLayout(res.layout!);

    for (const t of [0, 0.05, 0.15, 0.3, 0.5, 0.8, 1]) {
      const m0 = buildSolidMesh(solids[0]!, catalogPieceOffsetScene(path, 0, t));
      const m1 = buildSolidMesh(solids[1]!, catalogPieceOffsetScene(path, 1, t));
      expect(solidOverlapSamples(m0, m1), `collision at t=${t}`).toBe(0);
    }
  });

  it("keeps all European joints (including Lamello biscuit) collision-free throughout opening", () => {
    const host = new HostSession();
    const european = host.joineryStyleGallery().find((s) => s.style === "european")?.types ?? [];
    expect(european.length).toBeGreaterThanOrEqual(11);

    for (const item of european) {
      const res = host.applyCatalogJoint(item.id);
      expect(res.ok).toBe(true);
      const path = catalogAssemblyPathFor(item.id, res.layout);
      const solids = solidsForLayout(res.layout!);

      for (const t of [0, 0.1, 0.25, 0.5, 0.8, 1]) {
        const meshes = solids.map((s) => buildSolidMesh(s, catalogPieceOffsetScene(path, s.timber, t)));
        for (let i = 0; i < meshes.length; i++) {
          for (let j = i + 1; j < meshes.length; j++) {
            expect(
              solidOverlapSamples(meshes[i]!, meshes[j]!),
              `${item.id} T${i + 1}-T${j + 1} collided at t=${t}`,
            ).toBe(0);
          }
        }
      }
    }
  });

  it("keeps Japanese dovetail, kama, fan-tenon, drop-lap, drop-scarf, and keyed-scarf main timbers collision-free", () => {
    const host = new HostSession();
    const checkedIds = [
      "jp-ari-kake",
      "jp-ari-hozo-sashi",
      "jp-koshikake-kamatsugi",
      "jp-kanawa-tsugi",
      "jp-okkake-daisen-tsugi",
      "jp-sato-oogi-hozo",
      "jp-sato-koshi-ire-mechigai-ari",
      "jp-sato-aigaki-tsugi",
      "jp-sato-koyadaimochi-tsugi",
      "jp-sato-wanagi-komi",
      "jp-sumiyoshi-conn-01-half-dovetail",
      "jp-sumiyoshi-conn-04-housed-dovetail",
      "jp-sumiyoshi-conn-08-housed-dovetail",
      "jp-sumiyoshi-conn-12-bevelled-halving",
      "jp-sumiyoshi-conn-12-tee-girder",
      "jp-sumiyoshi-splice-06-housed-tenon",
      "jp-sumiyoshi-splice-07-miyajima",
      "jp-sumiyoshi-splice-07-quadruple-faced",
      "jp-sumiyoshi-splice-07-triple-faced-keyed",
    ];

    for (const id of checkedIds) {
      const res = host.applyCatalogJoint(id);
      expect(res.ok, `Expected ${id} to apply`).toBe(true);
      const path = catalogAssemblyPathFor(id, res.layout);
      const solids = solidsForLayout(res.layout!).filter((s) => s.timber < 2);

      for (const t of [0, 0.1, 0.25, 0.5, 0.8, 1]) {
        const m0 = buildSolidMesh(solids[0]!, catalogPieceOffsetScene(path, 0, t));
        const m1 = buildSolidMesh(solids[1]!, catalogPieceOffsetScene(path, 1, t));
        expect(solidOverlapSamples(m0, m1), `${id} T1-T2 collided at t=${t}`).toBe(0);
      }
    }

    // Kanawa pin (T3) also stays clear of upper timber (T1) once withdrawn
    const kanawa = host.applyCatalogJoint("jp-kanawa-tsugi");
    const kPath = catalogAssemblyPathFor("jp-kanawa-tsugi", kanawa.layout);
    const kSolids = solidsForLayout(kanawa.layout!);
    for (const t of [0, 0.25, 0.5, 0.8, 1]) {
      const m0 = buildSolidMesh(kSolids[0]!, catalogPieceOffsetScene(kPath, 0, t));
      const m2 = buildSolidMesh(kSolids[2]!, catalogPieceOffsetScene(kPath, 2, t));
      expect(solidOverlapSamples(m0, m2), `jp-kanawa-tsugi T1-T3 collided at t=${t}`).toBe(0);
    }
  });
});
