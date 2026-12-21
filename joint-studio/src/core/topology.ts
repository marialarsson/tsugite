import { randomizeHeightFields } from "./edit.js";
import { evaluateJoint } from "./evaluate.js";
import { pickCatalogSeed } from "./gallerySeeds.js";
import type { Axis, Dir, FixedSide, JointParams } from "./types.js";

export function listUnblocked(sides: FixedSide[][]): FixedSide[] {
  const blocked = new Set(sides.flat().map(sideKey));
  const out: FixedSide[] = [];
  for (let ax = 0 as Axis; ax < 3; ax = (ax + 1) as Axis) {
    for (let dir = 0 as Dir; dir < 2; dir = (dir + 1) as Dir) {
      if (!blocked.has(sideKey({ ax, dir }))) out.push({ ax, dir });
    }
  }
  return out;
}

export function sideKey(s: FixedSide): string {
  return `${s.ax},${s.dir}`;
}

export function sidesEqual(a: FixedSide[], b: FixedSide[]): boolean {
  if (a.length !== b.length) return false;
  const sa = new Set(a.map(sideKey));
  return b.every((s) => sa.has(sideKey(s)));
}

export function isSideUnique(side: FixedSide, others: FixedSide[]): boolean {
  return !others.some((o) => o.ax === side.ax && o.dir === side.dir);
}

/** Propose L↔T move along the timber's current axis. */
export function proposeTimberMove(
  current: FixedSide[],
  mode: "to-t" | "flip-l" | "to-l0" | "to-l1",
): FixedSide[] {
  const ax = current[0]?.ax ?? 0;
  const dir = current[0]?.dir ?? 0;
  if (mode === "to-t") return [{ ax, dir: 0 }, { ax, dir: 1 }];
  if (mode === "flip-l") return [{ ax, dir: (1 - dir) as Dir }];
  if (mode === "to-l0") return [{ ax, dir: 0 }];
  return [{ ax, dir: 1 }];
}

/** Propose 90° rotation onto another free axis. */
export function proposeTimberRotate(
  current: FixedSide[],
  targetAx: Axis,
  clockwise: boolean,
  screenFlip: boolean,
): FixedSide[] {
  const compAx = current[0]?.ax ?? 0;
  return current.map((side) => {
    let ndir = side.dir;
    let ordered = false;
    if (compAx < targetAx && targetAx - compAx === 1) ordered = true;
    if (targetAx < compAx && compAx - targetAx === 2) ordered = true;
    if ((clockwise && !ordered) || (!clockwise && ordered)) ndir = (1 - ndir) as Dir;
    if (screenFlip) ndir = (1 - ndir) as Dir;
    return { ax: targetAx, dir: ndir };
  });
}

export function validateTimberSides(
  proposed: FixedSide[],
  allSides: FixedSide[][],
  timberIndex: number,
  sax: Axis,
  noc: number,
): boolean {
  const unblocked = listUnblocked(allSides);
  const current = allSides[timberIndex] ?? [];
  for (const side of proposed) {
    if (side.ax === sax && side.dir === 0 && timberIndex !== 0) return false;
    if (side.ax === sax && side.dir === 1 && timberIndex !== noc - 1) return false;
    if (isSideUnique(side, current) && isSideUnique(side, unblocked)) return false;
  }
  return true;
}

export function setTimberFixedSides(
  params: JointParams,
  timberIndex: number,
  sides: FixedSide[],
): JointParams | null {
  const next = params.fixedSides.map((s, i) =>
    i === timberIndex ? sides.map((x) => ({ ...x })) : s.map((x) => ({ ...x })),
  );
  if (
    !validateTimberSides(
      sides,
      params.fixedSides,
      timberIndex,
      params.slidingAxis,
      params.timberCount,
    )
  ) {
    return null;
  }
  return { ...params, fixedSides: next };
}

/**
 * Port of Types.update_number_of_components:
 * insert/pop fixed sides from unblocked slots, then randomize height fields.
 * Always honors the requested count (2–6); never silently stays at 4 when 5/6
 * was asked for (that happened when free cube faces ran out mid-insert).
 */
export function resizeTimberCount(
  params: JointParams,
  count: number,
  rng: () => number = Math.random,
): JointParams {
  const newNoc = Math.max(2, Math.min(6, Math.round(count)));
  if (newNoc === params.timberCount) return params;

  let sides = params.fixedSides.map((s) => s.map((x) => ({ ...x })));
  const sax = params.slidingAxis;
  const wasDefault =
    sidesKeyList(sides) === sidesKeyList(defaultFixedSides(params.timberCount, sax));

  if (wasDefault) {
    // Canonical jump keeps gallery seeds aligned for 3–4 and fills all faces at 5–6.
    sides = defaultFixedSides(newNoc, sax).map((g) => g.map((x) => ({ ...x })));
  } else if (newNoc > params.timberCount) {
    const toAdd = newNoc - params.timberCount;
    for (let i = 0; i < toAdd; i++) {
      const unblocked = listUnblocked(sides);
      if (unblocked.length === 0) break;
      const pick = pickCanonicalSide(unblocked, sides, sax, i, rng);
      const last = sides[sides.length - 1]?.[0];
      // Match Tsugite: insert before the sliding-axis tail, otherwise append.
      if (last && last.ax === sax) {
        sides = [...sides.slice(0, -1), [pick], sides[sides.length - 1]];
      } else {
        sides = [...sides, [pick]];
      }
    }
  } else {
    const toRemove = params.timberCount - newNoc;
    for (let i = 0; i < toRemove; i++) {
      if (sides.length <= 2) break;
      // Prefer removing a middle timber (keep sliding-axis ends when present).
      if (sides.length >= 3 && sides[sides.length - 1]?.[0]?.ax === sax) {
        sides = [...sides.slice(0, -2), sides[sides.length - 1]];
      } else {
        sides = sides.slice(0, -1);
      }
    }
  }

  // If incremental edit could not reach the requested count (no free faces),
  // fall back to the canonical layout for that count — do not keep the old noc.
  if (sides.length !== newNoc) {
    sides = defaultFixedSides(newNoc, sax).map((g) => g.map((x) => ({ ...x })));
  }

  const withCount = { ...params, timberCount: newNoc, fixedSides: sides };
  // Tsugite always randomizes geometry after a timber-count change
  let next = randomizeHeightFields(withCount, rng);
  // Random almost never yields a valid 3+ timber joint — fall back to a catalog
  // seed for *this* timber count only (never downgrade 5→4 via a 4-timber seed).
  if (!evaluateJoint(next).valid) {
    const seed = pickCatalogSeed(next);
    if (seed) {
      next = { ...next, heightFields: seed };
    } else {
      const canonical = defaultFixedSides(newNoc, sax).map((g) => g.map((x) => ({ ...x })));
      const withCanon = { ...next, timberCount: newNoc, fixedSides: canonical };
      const canonSeed = pickCatalogSeed(withCanon);
      if (canonSeed) next = { ...withCanon, heightFields: canonSeed };
    }
  }
  return next;
}

function sidesKeyList(sides: FixedSide[][]): string {
  return sides.map((g) => g.map((s) => `${s.ax},${s.dir}`).join(".")).join("|");
}

/** Prefer unused axis + dir 0 (matches defaultFixedSides / gallery seeds). */
function pickCanonicalSide(
  unblocked: FixedSide[],
  sides: FixedSide[][],
  sax: Axis,
  addIndex: number,
  rng: () => number,
): FixedSide {
  const usedAxes = new Set(sides.map((s) => s[0]?.ax));
  const preferred = unblocked.filter((s) => !usedAxes.has(s.ax));
  const pool = preferred.length ? preferred : unblocked;
  const canonicalAx = (((sax + 1 + addIndex) % 3) as Axis);
  const canonical =
    pool.find((s) => s.ax === canonicalAx && s.dir === 0) ??
    pool.find((s) => s.dir === 0) ??
    pool[Math.floor(rng() * pool.length)];
  return canonical;
}

export function setResolution(
  params: JointParams,
  resolution: number,
  rng: () => number = Math.random,
): JointParams {
  const dim = Math.max(2, Math.min(5, Math.round(resolution)));
  if (dim === params.resolution) return params;
  // Tsugite rebuilds geometry on resolution change — use fresh monotonic random fields
  return randomizeHeightFields({ ...params, resolution: dim, heightFields: [] }, rng);
}

export function setSlidingAxis(params: JointParams, sax: Axis): JointParams | null {
  const fixedSides = defaultFixedSides(params.timberCount, sax);
  return { ...params, slidingAxis: sax, fixedSides };
}

/**
 * Canonical fixed-side layout for `noc` timbers (2–6).
 * Sliding-axis ends stay first/last; remaining cube faces fill the middle
 * (Tsugite: up to six faces of the joint cube).
 */
export function defaultFixedSides(noc: number, sax: Axis): FixedSide[][] {
  const n = Math.max(2, Math.min(6, Math.round(noc)));
  const other = ((sax + 1) % 3) as Axis;
  const other2 = ((sax + 2) % 3) as Axis;
  if (n === 2) {
    return [
      [{ ax: sax, dir: 0 }],
      [{ ax: sax, dir: 1 }],
    ];
  }
  // Prefer unused axes first, then opposite dirs — covers all six cube faces at noc=6.
  const middles: FixedSide[][] = [
    [{ ax: other, dir: 0 }],
    [{ ax: other2, dir: 0 }],
    [{ ax: other, dir: 1 }],
    [{ ax: other2, dir: 1 }],
  ];
  const midCount = Math.min(4, n - 2);
  return [
    [{ ax: sax, dir: 0 }],
    ...middles.slice(0, midCount).map((g) => g.map((s) => ({ ...s }))),
    [{ ax: sax, dir: 1 }],
  ];
}
