/**
 * Built-in gallery of valid, strong joints (resolutions 3–5, up to 6 timbers).
 * Generated offline by `scripts/precomputeGalleryCatalog.mts` so the app does
 * not re-run combinatorial search on every gallery open.
 */

import catalogJson from "./data/galleryCatalog.json" with { type: "json" };
import type { GalleryEntry } from "./gallery.js";
import { sidesFromKey, sidesKey, normalizeSidesToSax2 } from "./gallerySeeds.js";
import { compareRankedScores, type RankBy } from "./suggestions.js";
import { DEFAULT_TIMBER_DIM_MM } from "./galleryLimits.js";
import { defaultFab } from "./types.js";
import type { JointParams } from "./types.js";

export const GALLERY_CATALOG_SCHEMA = 1 as const;
export const GALLERY_CATALOG_RES_MIN = 3;
export const GALLERY_CATALOG_RES_MAX = 5;

/** Compact stored joint: encoded height fields, glue area, friction area. */
export type CatalogJointRecord = [encoded: string, contact: number, friction: number];

export type CatalogSearchMethod = "exhaustive" | "search";

/** Strongest joints kept per topology × resolution cell. */
export const GALLERY_CATALOG_STORE_MAX = 256;

export interface GalleryCatalogBucket {
  timberCount: number;
  resolution: number;
  sidesKey: string;
  method: CatalogSearchMethod;
  evaluated: number;
  validCount: number;
  /** Strong joints found (may exceed the stored slice). */
  strongFound: number;
  /** Stored strongest joints (≤ GALLERY_CATALOG_STORE_MAX). */
  strongCount: number;
  entries: CatalogJointRecord[];
}

export interface GalleryCatalogFile {
  schemaVersion: typeof GALLERY_CATALOG_SCHEMA;
  generatedAt: string;
  minResolution: number;
  maxResolution: number;
  maxTimberCount: number;
  buckets: GalleryCatalogBucket[];
}

export interface GalleryCatalogCoverageCell {
  timberCount: number;
  resolution: number;
  sidesKey: string;
  method: CatalogSearchMethod | null;
  strongCount: number;
  strongFound: number;
  exhaustive: boolean;
}

const DATA = catalogJson as GalleryCatalogFile;

const bucketIndex = new Map<string, GalleryCatalogBucket>();
for (const bucket of DATA.buckets) {
  bucketIndex.set(catalogBucketKey(bucket.timberCount, bucket.resolution, bucket.sidesKey), bucket);
}

export function catalogBucketKey(timberCount: number, resolution: number, sidesKeyValue: string): string {
  return `${timberCount}:${resolution}:${sidesKeyValue}`;
}

export function catalogSidesKey(params: Pick<JointParams, "fixedSides" | "slidingAxis">): string {
  return sidesKey(normalizeSidesToSax2(params.fixedSides, params.slidingAxis));
}

export function encodeHeightFields(heightFields: number[][][]): string {
  let out = "";
  for (const field of heightFields) {
    for (const row of field) {
      for (const cell of row) out += cell;
    }
  }
  return out;
}

/**
 * Embed a lower-resolution height field in a finer grid (nearest block +
 * scaled heights). Used to seed 4×4 / 5×5 cells from known 3×3 joints.
 */
export function liftHeightFields(heightFields: number[][][], newDim: number): number[][][] {
  const oldDim = heightFields[0]?.length ?? 0;
  if (oldDim === 0 || oldDim === newDim) return heightFields.map((f) => f.map((r) => [...r]));
  const lifted = heightFields.map((field) => {
    const out: number[][] = [];
    for (let i = 0; i < newDim; i++) {
      const si = Math.min(oldDim - 1, Math.floor((i * oldDim) / newDim));
      const row: number[] = [];
      for (let j = 0; j < newDim; j++) {
        const sj = Math.min(oldDim - 1, Math.floor((j * oldDim) / newDim));
        const scaled = Math.round((field[si][sj] * newDim) / oldDim);
        row.push(Math.max(0, Math.min(newDim, scaled)));
      }
      out.push(row);
    }
    return out;
  });
  for (let i = 0; i < newDim; i++) {
    for (let j = 0; j < newDim; j++) {
      let prev = 0;
      for (let f = 0; f < lifted.length; f++) {
        if (lifted[f][i][j] < prev) lifted[f][i][j] = prev;
        prev = lifted[f][i][j];
      }
    }
  }
  return lifted;
}

export function decodeHeightFields(encoded: string, fieldCount: number, dim: number): number[][][] {
  const need = fieldCount * dim * dim;
  if (encoded.length !== need) {
    throw new Error(`catalog height-field length ${encoded.length} != ${need}`);
  }
  const hfs: number[][][] = [];
  let o = 0;
  for (let f = 0; f < fieldCount; f++) {
    const field: number[][] = [];
    for (let i = 0; i < dim; i++) {
      const row: number[] = [];
      for (let j = 0; j < dim; j++) {
        row.push(Number(encoded[o++]));
      }
      field.push(row);
    }
    hfs.push(field);
  }
  return hfs;
}

export function galleryCatalogFile(): GalleryCatalogFile {
  return DATA;
}

export function catalogBucketFor(
  params: Pick<JointParams, "timberCount" | "resolution" | "fixedSides" | "slidingAxis">,
): GalleryCatalogBucket | undefined {
  return bucketIndex.get(
    catalogBucketKey(params.timberCount, params.resolution, catalogSidesKey(params)),
  );
}

/** True when this topology was precomputed (including an empty result). */
export function hasCatalogBucket(
  params: Pick<JointParams, "timberCount" | "resolution" | "fixedSides" | "slidingAxis">,
): boolean {
  return catalogBucketFor(params) !== undefined;
}

export function catalogEntriesFromBucket(
  bucket: GalleryCatalogBucket,
  rankBy: RankBy = "strength",
): GalleryEntry[] {
  const fields = bucket.timberCount - 1;
  const dim = bucket.resolution;
  const raw = bucket.entries.map((record, i) => {
    const [encoded, contactScore, frictionScore] = record;
    return {
      id: `gal-${i}`,
      heightFields: decodeHeightFields(encoded, fields, dim),
      label: `#${i + 1}`,
      contactScore,
      frictionScore,
      strengthScore: contactScore + frictionScore,
    };
  });
  return raw
    .sort((a, b) => compareRankedScores(a, b, rankBy))
    .map((e, i) => ({
      ...e,
      id: `gal-${i}`,
      label: `#${i + 1} · strength ${e.strengthScore} · glue ${e.contactScore} · fric ${e.frictionScore}`,
    }));
}

/**
 * Built-in strong joints for this topology, or `null` when the cell was not
 * precomputed (caller should search). An empty array means the hunt finished
 * and found nothing worth saving.
 */
export function lookupCatalog(
  params: Pick<JointParams, "timberCount" | "resolution" | "fixedSides" | "slidingAxis">,
  rankBy: RankBy = "strength",
): GalleryEntry[] | null {
  const bucket = catalogBucketFor(params);
  if (!bucket) return null;
  return catalogEntriesFromBucket(bucket, rankBy);
}

export function resolutionsWithCatalogJoints(timberCount: number): number[] {
  const set = new Set<number>();
  for (const bucket of DATA.buckets) {
    if (bucket.timberCount === timberCount && bucket.strongCount > 0) set.add(bucket.resolution);
  }
  return [...set].sort((a, b) => a - b);
}

export function galleryCatalogCoverageTable(): GalleryCatalogCoverageCell[] {
  return DATA.buckets.map((b) => ({
    timberCount: b.timberCount,
    resolution: b.resolution,
    sidesKey: b.sidesKey,
    method: b.method,
    strongCount: b.strongCount,
    strongFound: b.strongFound,
    exhaustive: b.method === "exhaustive",
  }));
}

export function catalogJointParams(input: {
  timberCount: number;
  resolution: number;
  sidesKey: string;
  heightFields?: number[][][];
}): JointParams {
  const dim = input.resolution;
  const fields = input.timberCount - 1;
  const heightFields =
    input.heightFields ??
    Array.from({ length: fields }, () =>
      Array.from({ length: dim }, () => Array.from({ length: dim }, () => 0)),
    );
  return {
    slidingAxis: 2,
    timberCount: input.timberCount,
    resolution: dim,
    angleDeg: 0,
    timberDimsMm: [DEFAULT_TIMBER_DIM_MM, DEFAULT_TIMBER_DIM_MM, DEFAULT_TIMBER_DIM_MM],
    fixedSides: sidesFromKey(input.sidesKey),
    heightFields,
    fab: defaultFab(),
  };
}
