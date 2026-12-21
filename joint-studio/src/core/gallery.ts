import { evaluateVoxelMatrix } from "./evaluate.js";
import { cloneHfs, randomizeHeightFields } from "./edit.js";
import { lookupCatalog } from "./galleryCatalog.js";
import { catalogSeedsFor } from "./gallerySeeds.js";
import { areaScores, compareRankedScores, type RankBy } from "./suggestions.js";
import type { EvaluationResult, JointParams } from "./types.js";
import { matFromFields } from "./voxels.js";

export interface GalleryEntry {
  id: string;
  heightFields: number[][][];
  label: string;
  contactScore: number;
  frictionScore: number;
  /** Combined hold: glue/contact area + friction area. */
  strengthScore: number;
}

export interface BuildGalleryOptions {
  /** Max random attempts. Default 800 (300 when res > 3). */
  attempts?: number;
  rankBy?: RankBy;
  /**
   * Optional hard cap after ranking. Omit to keep every unique valid joint
   * found during the search (recommended for gallery mode).
   */
  limit?: number;
  /**
   * Cap on neighborhood expansions from seeds (3+ timber joints rely on this).
   * Default 4000 evaluations.
   */
  expandBudget?: number;
  /**
   * Use the baked-in catalog when this topology was precomputed.
   * Default true — set false when generating the catalog itself.
   */
  useCatalog?: boolean;
  /** Extra expansion roots (e.g. resolution-lifted joints). */
  extraSeeds?: number[][][][];
}

/**
 * Valid joints for the current topology.
 * Uses the baked-in catalog when this cell was precomputed; otherwise a
 * seeded random search plus neighborhood expansion (needed for unlisted
 * topologies). Returns every unique valid joint found unless `limit` is set.
 */
export function buildGallery(
  params: JointParams,
  limitOrOptions: number | BuildGalleryOptions = {},
  attemptsArg?: number,
  rankByArg?: RankBy,
): GalleryEntry[] {
  // Back-compat: buildGallery(params, limit, attempts, rankBy)
  const options: BuildGalleryOptions =
    typeof limitOrOptions === "number"
      ? { limit: limitOrOptions, attempts: attemptsArg, rankBy: rankByArg }
      : limitOrOptions;

  const attempts = options.attempts ?? 800;
  const rankBy = options.rankBy ?? "strength";
  const limit = options.limit;
  const expandBudget = options.expandBudget ?? 4000;

  if (options.useCatalog !== false) {
    const ready = lookupCatalog(params, rankBy);
    if (ready) return limit === undefined ? ready : ready.slice(0, limit);
  }

  const out: GalleryEntry[] = [];
  const seen = new Set<string>();
  const expandRoots: number[][][][] = [];
  let seed = 1;
  const rng = () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  };

  const evaluate = (heightFields: number[][][]): EvaluationResult => {
    const next = { ...params, heightFields };
    const mat = matFromFields(heightFields, params.slidingAxis);
    return evaluateVoxelMatrix(mat, next);
  };

  const recordValid = (heightFields: number[][][], evaluation: EvaluationResult) => {
    const scores = areaScores(evaluation);
    out.push({
      id: `gal-${out.length}`,
      heightFields,
      label: `Valid ${out.length + 1}`,
      contactScore: scores.contactScore,
      frictionScore: scores.frictionScore,
      strengthScore: scores.strengthScore,
    });
  };

  const validKeys = new Set<string>();

  /** Returns true when the candidate is valid (new or already recorded). */
  const consider = (heightFields: number[][][], asExpandRoot: boolean): boolean => {
    const k = JSON.stringify(heightFields);
    if (seen.has(k)) {
      const ok = validKeys.has(k);
      if (ok && asExpandRoot) expandRoots.push(cloneHfs(heightFields));
      return ok;
    }
    seen.add(k);
    const evaluation = evaluate(heightFields);
    if (!evaluation.valid) return false;
    validKeys.add(k);
    recordValid(cloneHfs(heightFields), evaluation);
    if (asExpandRoot) expandRoots.push(cloneHfs(heightFields));
    return true;
  };

  const catalog = [...catalogSeedsFor(params), ...(options.extraSeeds ?? [])];
  // 5–6 timber joints rarely have random hits (Tsugite: few/no solutions). Avoid
  // burning the UI thread on an 800-attempt search when we have no seeds.
  const hardNoc = params.timberCount >= 5;
  const maxAttempts = hardNoc
    ? Math.min(attempts, 120)
    : params.resolution <= 3
      ? attempts
      : Math.min(attempts, 300);

  // 1) Random search (works well for 2-timber joints)
  for (let a = 0; a < maxAttempts; a++) {
    const next = randomizeHeightFields(params, rng);
    consider(next.heightFields, false);
  }

  // 2) Catalog seeds + current geometry as expansion roots
  for (const s of catalog) {
    consider(s, true);
  }
  consider(cloneHfs(params.heightFields), true);

  // 3) Neighborhood expansion — essential for 3–4 timbers (random almost never hits).
  // Skip for easy 2-timber topologies when random already found plenty.
  const needsExpand =
    expandRoots.length > 0 && (params.timberCount >= 3 || out.length === 0);
  if (needsExpand) {
    const budget = hardNoc ? Math.min(expandBudget, 800) : expandBudget;
    expandFromSeeds(params, expandRoots, consider, budget);
  }

  out.sort((a, b) => compareRankedScores(a, b, rankBy));
  const ranked = limit === undefined ? out : out.slice(0, limit);
  return ranked.map((e, i) => ({
    ...e,
    id: `gal-${i}`,
    label: `#${i + 1} · strength ${e.strengthScore} · glue ${e.contactScore} · fric ${e.frictionScore}`,
  }));
}

/**
 * BFS over monotonic unit edits from known-valid seeds.
 * This is how we populate the gallery for 3+ timbers.
 */
function expandFromSeeds(
  params: JointParams,
  seeds: number[][][][],
  consider: (hfs: number[][][], asExpandRoot: boolean) => boolean,
  budget: number,
): void {
  const dim = params.resolution;
  const queue: number[][][][] = [];
  const queued = new Set<string>();

  for (const s of seeds) {
    const k = JSON.stringify(s);
    if (queued.has(k)) continue;
    queued.add(k);
    queue.push(cloneHfs(s));
  }

  let evals = 0;
  while (queue.length && evals < budget) {
    const base = queue.shift()!;
    for (let f = 0; f < base.length; f++) {
      for (let i = 0; i < dim; i++) {
        for (let j = 0; j < dim; j++) {
          for (const d of [-1, 1] as const) {
            if (evals >= budget) return;
            const hfs = cloneHfs(base);
            const nv = hfs[f][i][j] + d;
            if (nv < 0 || nv > dim) continue;
            hfs[f][i][j] = nv;
            // Keep columns monotonic across fields (same as editHeightFields)
            for (let f2 = f + 1; f2 < hfs.length; f2++) {
              if (hfs[f2][i][j] < nv) hfs[f2][i][j] = nv;
            }
            for (let f2 = 0; f2 < f; f2++) {
              if (hfs[f2][i][j] > nv) hfs[f2][i][j] = nv;
            }
            const k = JSON.stringify(hfs);
            if (queued.has(k)) continue;
            queued.add(k);
            evals++;
            if (consider(hfs, false)) queue.push(hfs);
          }
        }
      }
    }
  }
}
