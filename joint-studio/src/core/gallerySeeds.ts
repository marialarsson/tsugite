import {
  RESOLUTION_MAX,
  RESOLUTION_MIN,
  TIMBER_COUNT_MAX,
  TIMBER_COUNT_MIN,
} from "./galleryLimits.js";
import { cloneHfs } from "./edit.js";
import { defaultFixedSides } from "./topology.js";
import type { Axis, Dir, FixedSide, JointParams } from "./types.js";

/**
 * Built-in valid height-field seeds for gallery / timber-count fallbacks.
 *
 * Seeds are keyed by (timberCount, resolution, sidesKey). Physical timber
 * cross-section (mm) does **not** affect voxel validity — see galleryLimits
 * for the 300 mm (30 cm) fabrication cap.
 *
 * All sidesKey values are sax-normalized (sliding axis remapped to 2).
 */

export interface GallerySeed {
  timberCount: number;
  resolution: number;
  /** Fixed sides with sliding axis remapped to 2. */
  sidesKey: string;
  heightFields: number[][][];
  /** Provenance for the coverage table. */
  source?: string;
}

export interface GallerySeedCoverageCell {
  timberCount: number;
  resolution: number;
  /** Default-topology sidesKey for this noc (sax-normalized). */
  defaultSidesKey: string;
  /** Number of catalog seeds for the default topology at this cell. */
  defaultSeedCount: number;
  /** Total catalog seeds for this noc×res (any topology). */
  seedCount: number;
}

/** 3_1.tsu HFS */
const HFS_3_1: number[][][] = [
  [
    [0, 2, 0],
    [0, 3, 0],
    [0, 0, 0],
  ],
  [
    [1, 2, 2],
    [1, 3, 2],
    [1, 1, 2],
  ],
];

/** 3_2.tsu HFS */
const HFS_3_2: number[][][] = [
  [
    [0, 2, 0],
    [0, 3, 0],
    [0, 0, 0],
  ],
  [
    [2, 2, 1],
    [2, 3, 1],
    [2, 1, 1],
  ],
];

/** Default 3-timber @ res 3 */
const HFS_3_DEFAULT: number[][][] = [
  [
    [1, 1, 1],
    [1, 0, 2],
    [2, 2, 2],
  ],
  [
    [3, 1, 3],
    [3, 0, 3],
    [3, 3, 3],
  ],
];

/** Default 4-timber @ res 3 */
const HFS_4_A: number[][][] = [
  [
    [0, 3, 0],
    [0, 0, 0],
    [2, 1, 0],
  ],
  [
    [2, 3, 3],
    [1, 1, 2],
    [2, 1, 2],
  ],
  [
    [2, 3, 3],
    [3, 3, 3],
    [3, 3, 3],
  ],
];

const HFS_4_B: number[][][] = [
  [
    [2, 0, 0],
    [1, 0, 0],
    [0, 0, 2],
  ],
  [
    [2, 2, 1],
    [1, 2, 2],
    [0, 1, 2],
  ],
  [
    [3, 3, 1],
    [1, 3, 2],
    [3, 3, 2],
  ],
];

const HFS_4_C: number[][][] = [
  [
    [0, 2, 0],
    [0, 0, 0],
    [1, 1, 3],
  ],
  [
    [2, 2, 2],
    [1, 1, 2],
    [1, 1, 3],
  ],
  [
    [3, 3, 3],
    [1, 3, 2],
    [3, 3, 3],
  ],
];

/** Default 4-timber @ res 4 (offline hunt). */
const HFS_4_RES4: number[][][] = [
  [
    [0, 0, 0, 3],
    [0, 0, 0, 2],
    [1, 1, 0, 1],
    [0, 2, 2, 3],
  ],
  [
    [1, 3, 1, 3],
    [0, 3, 2, 2],
    [1, 1, 2, 1],
    [0, 2, 2, 3],
  ],
  [
    [4, 4, 1, 3],
    [4, 4, 4, 2],
    [4, 4, 4, 1],
    [4, 4, 2, 3],
  ],
];

/**
 * Master seed table. Cells without entries are still listed by
 * `gallerySeedCoverageTable()` with seedCount 0.
 */
export const GALLERY_SEED_TABLE: readonly GallerySeed[] = [
  // —— 2 timbers (default through-axis) ——
  {
    timberCount: 2,
    resolution: 3,
    sidesKey: "20_21",
    heightFields: [[[3, 0, 3], [1, 0, 3], [3, 0, 2]]],
    source: "hunt",
  },
  {
    timberCount: 2,
    resolution: 4,
    sidesKey: "20_21",
    heightFields: [
      [
        [0, 3, 3, 4],
        [3, 3, 0, 3],
        [1, 2, 1, 2],
        [4, 3, 2, 4],
      ],
    ],
    source: "hunt",
  },
  {
    timberCount: 2,
    resolution: 5,
    sidesKey: "20_21",
    heightFields: [
      [
        [3, 3, 4, 4, 4],
        [5, 5, 4, 4, 4],
        [3, 3, 2, 2, 3],
        [1, 3, 3, 5, 5],
        [0, 5, 1, 4, 0],
      ],
    ],
    source: "hunt",
  },

  // —— 3 timbers ——
  {
    timberCount: 3,
    resolution: 3,
    sidesKey: "20_00_21",
    heightFields: HFS_3_DEFAULT,
    source: "hunt",
  },
  {
    timberCount: 3,
    resolution: 3,
    sidesKey: "20_00_21",
    heightFields: HFS_3_1,
    source: "3_1.tsu",
  },
  {
    timberCount: 3,
    resolution: 3,
    sidesKey: "20_00_10",
    heightFields: HFS_3_1,
    source: "3_1.tsu",
  },
  {
    timberCount: 3,
    resolution: 3,
    sidesKey: "20_00_11",
    heightFields: HFS_3_2,
    source: "3_2.tsu",
  },

  // —— 4 timbers ——
  {
    timberCount: 4,
    resolution: 3,
    sidesKey: "20_00_10_21",
    heightFields: HFS_4_A,
    source: "hunt",
  },
  {
    timberCount: 4,
    resolution: 3,
    sidesKey: "20_00_10_21",
    heightFields: HFS_4_B,
    source: "hunt",
  },
  {
    timberCount: 4,
    resolution: 3,
    sidesKey: "20_00_10_21",
    heightFields: HFS_4_C,
    source: "hunt",
  },
  {
    timberCount: 4,
    resolution: 4,
    sidesKey: "20_00_10_21",
    heightFields: HFS_4_RES4,
    source: "hunt",
  },
];

/** Remap axes so `sax` → 2, `(sax+1)%3` → 0, `(sax+2)%3` → 1. */
export function normalizeSidesToSax2(sides: FixedSide[][], sax: Axis): FixedSide[][] {
  const mapAx = (ax: Axis): Axis => {
    if (ax === sax) return 2;
    if (ax === (((sax + 1) % 3) as Axis)) return 0;
    return 1;
  };
  return sides.map((group) => group.map((s) => ({ ax: mapAx(s.ax), dir: s.dir })));
}

export function sidesKey(sides: FixedSide[][]): string {
  return sides.map((g) => g.map((s) => `${s.ax}${s.dir}`).join(".")).join("_");
}

/** Inverse of `sidesKey` (sax-normalized keys use digits only, e.g. `20_00.01`). */
export function sidesFromKey(key: string): FixedSide[][] {
  return key.split("_").map((group) =>
    group.split(".").map((tok) => ({
      ax: Number(tok[0]) as Axis,
      dir: Number(tok[1]) as Dir,
    })),
  );
}

export function defaultSidesKey(timberCount: number, sax: Axis = 2): string {
  return sidesKey(normalizeSidesToSax2(defaultFixedSides(timberCount, sax), sax));
}

/** Height fields from the seed catalog that match this joint's topology. */
export function catalogSeedsFor(params: JointParams): number[][][][] {
  const key = sidesKey(normalizeSidesToSax2(params.fixedSides, params.slidingAxis));
  return GALLERY_SEED_TABLE.filter(
    (s) =>
      s.timberCount === params.timberCount &&
      s.resolution === params.resolution &&
      s.sidesKey === key,
  ).map((s) => cloneHfs(s.heightFields));
}

/**
 * Prefer a known-valid height field for this topology (e.g. after adding a timber
 * when randomize almost never lands on a valid joint).
 */
export function pickCatalogSeed(params: JointParams): number[][][] | null {
  const seeds = catalogSeedsFor(params);
  return seeds[0] ?? null;
}

/** Whether the catalog has any seed for this noc×res×topology. */
export function hasCatalogSeeds(params: Pick<JointParams, "timberCount" | "resolution" | "fixedSides" | "slidingAxis">): boolean {
  return catalogSeedsFor(params as JointParams).length > 0;
}

/** Resolutions that have at least one default-topology seed for this timber count. */
export function resolutionsWithDefaultSeeds(timberCount: number): number[] {
  const key = defaultSidesKey(timberCount, 2);
  const set = new Set<number>();
  for (const s of GALLERY_SEED_TABLE) {
    if (s.timberCount === timberCount && s.sidesKey === key) set.add(s.resolution);
  }
  return [...set].sort((a, b) => a - b);
}

/**
 * Full coverage table for timberCount × resolution (default topology).
 * Physical timber mm size is intentionally omitted — it does not change seeds.
 */
export function gallerySeedCoverageTable(): GallerySeedCoverageCell[] {
  const cells: GallerySeedCoverageCell[] = [];
  for (let noc = TIMBER_COUNT_MIN; noc <= TIMBER_COUNT_MAX; noc++) {
    const defaultKey = defaultSidesKey(noc, 2);
    for (let res = RESOLUTION_MIN; res <= RESOLUTION_MAX; res++) {
      let defaultSeedCount = 0;
      let seedCount = 0;
      for (const s of GALLERY_SEED_TABLE) {
        if (s.timberCount !== noc || s.resolution !== res) continue;
        seedCount++;
        if (s.sidesKey === defaultKey) defaultSeedCount++;
      }
      cells.push({
        timberCount: noc,
        resolution: res,
        defaultSidesKey: defaultKey,
        defaultSeedCount,
        seedCount,
      });
    }
  }
  return cells;
}
