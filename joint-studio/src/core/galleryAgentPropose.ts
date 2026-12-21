/**
 * Local gallery-agent proposer for 5–6 timber cells.
 * Generates well-formed height fields; the host still evaluates validity.
 */

import { cloneHfs } from "./edit.js";
import { evaluateJoint } from "./evaluate.js";
import type { GalleryAgentProposal, GalleryAgentRequest } from "./galleryAgent.js";
import {
  catalogJointParams,
  decodeHeightFields,
  galleryCatalogFile,
} from "./galleryCatalog.js";
import { defaultSidesKey } from "./gallerySeeds.js";

function monotonicRandom(fields: number, dim: number, rng: () => number): number[][][] {
  const hfs = Array.from({ length: fields }, () =>
    Array.from({ length: dim }, () => Array.from({ length: dim }, () => 0)),
  );
  for (let i = 0; i < dim; i++) {
    for (let j = 0; j < dim; j++) {
      let prev = 0;
      for (let f = 0; f < fields; f++) {
        const v = prev + Math.floor(rng() * (dim - prev + 1));
        hfs[f][i][j] = v;
        prev = v;
      }
    }
  }
  return hfs;
}

function insertField(hfs: number[][][], dim: number, at: number, toward: number): number[][][] {
  const lo = at === 0 ? null : hfs[at - 1];
  const hi = at >= hfs.length ? null : hfs[at];
  const mid = Array.from({ length: dim }, (_, i) =>
    Array.from({ length: dim }, (_, j) => {
      const a = lo ? lo[i][j] : 0;
      const b = hi ? hi[i][j] : dim;
      if (toward >= 1) return b;
      if (toward <= 0) return a;
      return a + Math.round((b - a) * toward);
    }),
  );
  return [...hfs.slice(0, at).map((f) => f.map((r) => [...r])), mid, ...hfs.slice(at).map((f) => f.map((r) => [...r]))];
}

function donorFields(timberCount: number, dim: number): number[][][][] {
  const want = timberCount - 1;
  const key = defaultSidesKey(want, 2);
  const bucket = galleryCatalogFile().buckets.find(
    (b) => b.timberCount === want && b.resolution === dim && b.sidesKey === key,
  );
  if (!bucket?.entries.length) return [];
  return bucket.entries.map((e) => decodeHeightFields(e[0], want - 1, dim));
}

function unitEdit(hfs: number[][][], dim: number, rng: () => number): number[][][] {
  const next = cloneHfs(hfs);
  const f = Math.floor(rng() * next.length);
  const i = Math.floor(rng() * dim);
  const j = Math.floor(rng() * dim);
  const d = rng() < 0.5 ? -1 : 1;
  const nv = next[f][i][j] + d;
  if (nv < 0 || nv > dim) return next;
  next[f][i][j] = nv;
  for (let f2 = f + 1; f2 < next.length; f2++) if (next[f2][i][j] < nv) next[f2][i][j] = nv;
  for (let f2 = 0; f2 < f; f2++) if (next[f2][i][j] > nv) next[f2][i][j] = nv;
  return next;
}


/**
 * Propose joints for the agent request. When timberCount ≥ 5, searches from
 * lower-noc catalog donors plus random monotonic fields.
 */
export function proposeGalleryAgentJoints(
  request: GalleryAgentRequest,
  options: { rng?: () => number; budget?: number; includeUnverified?: boolean } = {},
): GalleryAgentProposal[] {
  const noc = request.topology.timberCount;
  const dim = request.topology.resolution;
  const fields = request.constraints.heightFieldCount;
  const limit = request.limit;
  let seed = 1;
  const rng =
    options.rng ??
    (() => {
      seed = (seed * 1664525 + 1013904223) % 4294967296;
      return seed / 4294967296;
    });
  const budget = options.budget ?? (noc >= 5 ? 8000 : 400);
  let evals = 0;
  const params = catalogJointParams({
    timberCount: noc,
    resolution: dim,
    sidesKey: defaultSidesKey(noc, request.topology.slidingAxis),
    heightFields: request.currentHeightFields,
  });
  params.fixedSides = request.topology.fixedSides.map((g) => g.map((s) => ({ ...s })));
  params.slidingAxis = request.topology.slidingAxis;

  const found: GalleryAgentProposal[] = [];
  const seen = new Set<string>();
  const check = (heightFields: number[][][]) => {
    evals++;
    return evaluateJoint({ ...params, heightFields });
  };
  const record = (heightFields: number[][][]): void => {
    if (found.length >= limit || evals >= budget) return;
    const key = JSON.stringify(heightFields);
    if (seen.has(key)) return;
    seen.add(key);
    if (!check(heightFields).valid) return;
    found.push({ heightFields: cloneHfs(heightFields) });
  };

  const climb = (start: number[][][], steps: number): void => {
    let cur = start;
    let best = check(cur).valid ? 1e9 : 0;
    for (let s = 0; s < steps && found.length < limit && evals < budget; s++) {
      const nxt = unitEdit(cur, dim, rng);
      const ev = check(nxt);
      if (ev.valid) {
        record(nxt);
        cur = nxt;
        best = 1e9;
        continue;
      }
      const score =
        ev.fabDirectionOk.filter(Boolean).length +
        ev.connected.filter(Boolean).length +
        ev.interlocks.filter(Boolean).length -
        ev.breakable.filter(Boolean).length -
        ev.checker.filter(Boolean).length;
      if (score >= best || rng() < 0.08) {
        cur = nxt;
        best = score;
      }
    }
  };

  if (noc >= 5) {
    const donors = donorFields(noc, dim);
    const use = Math.min(donors.length, 80);
    for (let d = 0; d < use && found.length < limit && evals < budget; d++) {
      const donor = donors[d];
      for (let at = 0; at <= donor.length && found.length < limit && evals < budget; at++) {
        for (const toward of [0, 0.35, 0.65, 1]) {
          if (found.length >= limit || evals >= budget) break;
          const hfs = insertField(donor, dim, at, toward);
          if (hfs.length !== fields) continue;
          record(hfs);
          climb(hfs, 40);
        }
      }
    }
  }

  const randomTries = Math.min(budget, found.length >= limit ? 0 : 400);
  for (let i = 0; i < randomTries && found.length < limit && evals < budget; i++) {
    const hfs = monotonicRandom(fields, dim, rng);
    record(hfs);
    if (i % 8 === 0) climb(hfs, 30);
  }

  if (noc === 5 && (dim === 4 || dim === 5)) {
    const start = dim === 4 ? starterFiveByFour() : liftToDim(starterFiveByFour(), 5);
    record(start);
    climb(start, Math.min(2400, budget));
  }

  if (found.length === 0 && options.includeUnverified) {
    for (let i = 0; i < Math.min(limit, 8); i++) {
      found.push({ heightFields: monotonicRandom(fields, dim, rng), note: "unverified" });
    }
  }
  return found;
}

/** Near-valid 5-timber 4×4 (fails only interlock) used as an agent seed. */
function starterFiveByFour(): number[][][] {
  return [
    [
      [0, 0, 0, 2],
      [0, 0, 0, 2],
      [1, 2, 0, 2],
      [0, 2, 2, 1],
    ],
    [
      [1, 3, 1, 2],
      [0, 3, 2, 2],
      [1, 2, 2, 2],
      [0, 2, 2, 1],
    ],
    [
      [1, 3, 1, 2],
      [4, 3, 2, 2],
      [4, 2, 2, 2],
      [4, 2, 2, 1],
    ],
    [
      [1, 3, 1, 2],
      [4, 3, 2, 2],
      [4, 4, 2, 4],
      [4, 4, 4, 4],
    ],
  ];
}

function liftToDim(hfs: number[][][], newDim: number): number[][][] {
  const oldDim = hfs[0].length;
  return hfs.map((field) =>
    Array.from({ length: newDim }, (_, i) =>
      Array.from({ length: newDim }, (_, j) => {
        const si = Math.min(oldDim - 1, Math.floor((i * oldDim) / newDim));
        const sj = Math.min(oldDim - 1, Math.floor((j * oldDim) / newDim));
        return Math.min(newDim, Math.round((field[si][sj] * newDim) / oldDim));
      }),
    ),
  );
}
