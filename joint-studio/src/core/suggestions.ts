import { evaluateVoxelMatrix } from "./evaluate.js";
import { cloneHfs } from "./edit.js";
import type { EvaluationResult, JointParams } from "./types.js";
import { matFromFields } from "./voxels.js";

/** How to order gallery + suggestions. Strength = glue/contact + friction area. */
export type RankBy = "strength" | "friction" | "contact";

export interface JointSuggestion {
  heightFields: number[][][];
  /** 1 = one face nudge, 2 = two face nudges from current. */
  editDistance: number;
  contactScore: number;
  frictionScore: number;
  /** Combined hold: glue/contact area + friction area. */
  strengthScore: number;
}

/** How far / how many evaluations the nearby-edit search may spend. */
export interface SuggestionSearchLimits {
  maxEvals: number;
  maxDistance: 1 | 2;
}

/**
 * Cap nearby-edit search so 5×5 × 6-timber joints cannot freeze the studio.
 * Classic 3×3 topologies keep a full 1–2 edit search.
 */
export function suggestionSearchLimits(params: JointParams): SuggestionSearchLimits {
  const fields = Math.max(1, params.heightFields.length);
  const moveCount = fields * params.resolution * params.resolution * 2;
  if (moveCount <= 36) return { maxEvals: 2500, maxDistance: 2 };
  if (moveCount <= 80) return { maxEvals: 500, maxDistance: 2 };
  return { maxEvals: 80, maxDistance: 1 };
}

/**
 * Valid neighbors within edit distance 1–2 (Tsugite Types.produce_suggestions,
 * extended to two steps when one-edit is scarce).
 */
export function produceSuggestions(
  params: JointParams,
  limit = 4,
  maxDistance: 1 | 2 = 2,
  rankBy: RankBy = "strength",
): JointSuggestion[] {
  const limits = suggestionSearchLimits(params);
  const distanceCap = Math.min(maxDistance, limits.maxDistance) as 1 | 2;
  const budget = limits.maxEvals;
  const moves = enumerateUnitMoves(params);
  const found: JointSuggestion[] = [];
  const seen = new Set<string>();
  let evals = 0;

  const tryHf = (hfs: number[][][], distance: number): boolean => {
    if (evals >= budget) return false;
    const key = JSON.stringify(hfs);
    if (seen.has(key)) return true;
    seen.add(key);
    evals += 1;
    const next = { ...params, heightFields: hfs };
    const mat = matFromFields(hfs, params.slidingAxis);
    const evaluation = evaluateVoxelMatrix(mat, next);
    if (!evaluation.valid) return evals < budget;
    const scores = areaScores(evaluation);
    found.push({
      heightFields: hfs,
      editDistance: distance,
      contactScore: scores.contactScore,
      frictionScore: scores.frictionScore,
      strengthScore: scores.strengthScore,
    });
    return evals < budget;
  };

  // Distance 1
  for (const m of moves) {
    const hfs = applyMove(cloneHfs(params.heightFields), m);
    if (hfs && !tryHf(hfs, 1)) break;
    if (found.length >= limit * 3) break; // gather extras for ranking
  }

  // Distance 2 if needed / requested (skipped on large grids — O(moves²) freezes)
  if (distanceCap >= 2 && evals < budget) {
    outer: for (let a = 0; a < moves.length && found.length < limit * 4; a++) {
      const mid = applyMove(cloneHfs(params.heightFields), moves[a]);
      if (!mid) continue;
      for (let b = a; b < moves.length; b++) {
        // Allow same cell twice only if different deltas would stay in range — applyMove handles bounds
        const hfs = applyMove(cloneHfs(mid), moves[b]);
        if (!hfs) continue;
        // Skip pure distance-1 duplicates (second move noop)
        if (JSON.stringify(hfs) === JSON.stringify(mid)) continue;
        if (!tryHf(hfs, 2)) break outer;
        if (found.length >= limit * 4) break outer;
      }
    }
  }

  found.sort((x, y) => {
    if (x.editDistance !== y.editDistance) return x.editDistance - y.editDistance;
    return compareRankedScores(x, y, rankBy);
  });
  return found.slice(0, limit);
}

/** @deprecated Prefer produceSuggestions().map(s => s.heightFields) */
export function produceSuggestionHeightFields(
  params: JointParams,
  limit = 4,
): number[][][][] {
  return produceSuggestions(params, limit).map((s) => s.heightFields);
}

/** Cells whose timber owner changes between two height-field sets (for dashed hover). */
export function suggestionVoxelDiff(
  params: JointParams,
  before: number[][][],
  after: number[][][],
): {
  added: Array<{ timber: number; cell: [number, number, number] }>;
  removed: Array<{ timber: number; cell: [number, number, number] }>;
} {
  const a = matFromFields(before, params.slidingAxis);
  const b = matFromFields(after, params.slidingAxis);
  const dim = params.resolution;
  const added: Array<{ timber: number; cell: [number, number, number] }> = [];
  const removed: Array<{ timber: number; cell: [number, number, number] }> = [];
  for (let x = 0; x < dim; x++) {
    for (let y = 0; y < dim; y++) {
      for (let z = 0; z < dim; z++) {
        if (a[x][y][z] === b[x][y][z]) continue;
        removed.push({ timber: a[x][y][z], cell: [x, y, z] });
        added.push({ timber: b[x][y][z], cell: [x, y, z] });
      }
    }
  }
  return { added, removed };
}

interface UnitMove {
  field: number;
  i: number;
  j: number;
  delta: -1 | 1;
}

function enumerateUnitMoves(params: JointParams): UnitMove[] {
  const moves: UnitMove[] = [];
  for (let f = 0; f < params.heightFields.length; f++) {
    for (let i = 0; i < params.resolution; i++) {
      for (let j = 0; j < params.resolution; j++) {
        moves.push({ field: f, i, j, delta: -1 });
        moves.push({ field: f, i, j, delta: 1 });
      }
    }
  }
  return moves;
}

function applyMove(hfs: number[][][], m: UnitMove): number[][][] | null {
  const cur = hfs[m.field][m.i][m.j];
  const next = cur + m.delta;
  const dim = hfs[m.field].length;
  if (next < 0 || next > dim) return null;
  hfs[m.field][m.i][m.j] = next;
  return hfs;
}

function sumPositive(counts: number[]): number {
  return counts.reduce((s, c) => s + (c > 0 ? c : 0), 0);
}

/** Score helpers for gallery ranking. */
export function areaScores(evaluation: EvaluationResult): {
  contactScore: number;
  frictionScore: number;
  strengthScore: number;
} {
  const contactScore = sumPositive(evaluation.contactCounts);
  const frictionScore = sumPositive(evaluation.frictionCounts);
  return {
    contactScore,
    frictionScore,
    strengthScore: contactScore + frictionScore,
  };
}

/**
 * Minimum glue+friction face count worth saving.
 * Scales with the voxel layer (6 × resolution²): one voxel's six faces,
 * expanded to the current grid. At 3×3 that is 54 — just under the weakest
 * catalog 4-timber seed (59); at 4×4 it is 96.
 */
export function minSaveStrength(resolution: number): number {
  const dim = Math.max(1, Math.floor(resolution));
  return 6 * dim * dim;
}

/** Valid joints still need glue, friction, and enough combined area to save. */
export function meetsSaveStrength(
  scores: { contactScore: number; frictionScore: number; strengthScore?: number },
  resolution: number,
): boolean {
  const strength = scores.strengthScore ?? scores.contactScore + scores.frictionScore;
  return scores.contactScore > 0 && scores.frictionScore > 0 && strength >= minSaveStrength(resolution);
}

/** Primary sort key for gallery / suggestions (higher is stronger). */
export function rankScore(
  scores: { contactScore: number; frictionScore: number },
  rankBy: RankBy = "strength",
): number {
  if (rankBy === "friction") return scores.frictionScore;
  if (rankBy === "contact") return scores.contactScore;
  return scores.contactScore + scores.frictionScore;
}

/** Descending strength: primary metric, then friction, then glue. */
export function compareRankedScores(
  a: { contactScore: number; frictionScore: number },
  b: { contactScore: number; frictionScore: number },
  rankBy: RankBy = "strength",
): number {
  const primary = rankScore(b, rankBy) - rankScore(a, rankBy);
  if (primary !== 0) return primary;
  const friction = b.frictionScore - a.frictionScore;
  if (friction !== 0) return friction;
  return b.contactScore - a.contactScore;
}
