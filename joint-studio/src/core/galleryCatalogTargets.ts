/**
 * Topologies to bake into the offline gallery catalog.
 * Default layouts for 2–6 timbers plus the sample L / T / 3-way sides.
 */

import {
  GALLERY_CATALOG_RES_MAX,
  GALLERY_CATALOG_RES_MIN,
} from "./galleryCatalog.js";
import { GALLERY_SEED_TABLE, defaultSidesKey, sidesKey } from "./gallerySeeds.js";
import { defaultFixedSides } from "./topology.js";
import { TIMBER_COUNT_MAX, TIMBER_COUNT_MIN } from "./galleryLimits.js";

export interface CatalogTopologyTarget {
  timberCount: number;
  resolution: number;
  sidesKey: string;
}

/** Extra sax-normalized layouts from the sample joints (L_1, T_1). */
const SAMPLE_SIDES: ReadonlyArray<{ timberCount: number; sidesKey: string }> = [
  { timberCount: 2, sidesKey: "20_00" },
  { timberCount: 2, sidesKey: "20_10" },
  { timberCount: 2, sidesKey: "20_00.01" },
  { timberCount: 2, sidesKey: "20_10.11" },
];

export function catalogTopologyTargets(): CatalogTopologyTarget[] {
  const seen = new Set<string>();
  const out: CatalogTopologyTarget[] = [];

  const add = (timberCount: number, resolution: number, sidesKeyValue: string) => {
    const id = `${timberCount}:${resolution}:${sidesKeyValue}`;
    if (seen.has(id)) return;
    seen.add(id);
    out.push({ timberCount, resolution, sidesKey: sidesKeyValue });
  };

  for (let noc = TIMBER_COUNT_MIN; noc <= TIMBER_COUNT_MAX; noc++) {
    const def = defaultSidesKey(noc, 2);
    for (let res = GALLERY_CATALOG_RES_MIN; res <= GALLERY_CATALOG_RES_MAX; res++) {
      add(noc, res, def);
    }
  }

  for (const extra of SAMPLE_SIDES) {
    for (let res = GALLERY_CATALOG_RES_MIN; res <= GALLERY_CATALOG_RES_MAX; res++) {
      add(extra.timberCount, res, extra.sidesKey);
    }
  }

  for (const seed of GALLERY_SEED_TABLE) {
    if (seed.resolution < GALLERY_CATALOG_RES_MIN || seed.resolution > GALLERY_CATALOG_RES_MAX) {
      continue;
    }
    add(seed.timberCount, seed.resolution, seed.sidesKey);
  }

  return out;
}

export function defaultCatalogSidesKey(timberCount: number): string {
  return sidesKey(defaultFixedSides(timberCount, 2));
}
