/**
 * Empty-gallery guidance and the voxel grid used when asking a gallery agent.
 * 3×3 is too coarse for strong 4+ timber joints; 5–6 rarely have solutions there.
 */

import { resolutionsWithCatalogJoints } from "./galleryCatalog.js";
import {
  RESOLUTION_MAX,
  RESOLUTION_MIN,
  clampResolution,
  clampTimberCount,
} from "./galleryLimits.js";
import { resolutionsWithDefaultSeeds } from "./gallerySeeds.js";

export interface GalleryResolutionHint {
  /** Next resolution to try, or null when none is more promising. */
  resolution: number | null;
  /** Copy for the empty-state UI. */
  message: string;
}

/**
 * Realistic voxel grid when asking a gallery agent.
 * 3×3 is enough for 2–3 timbers; 4+ need more cells to interlock.
 */
export const AGENT_VOXEL_RESOLUTION: Readonly<Record<number, number>> = {
  2: 3,
  3: 3,
  4: 4,
  5: 4,
  6: 5,
};

export function agentVoxelResolution(timberCount: number): number {
  const noc = clampTimberCount(timberCount);
  return AGENT_VOXEL_RESOLUTION[noc] ?? 3;
}

/** Raise (never lower) the current grid to the agent-realistic resolution. */
export function resolutionForAgentGallery(input: {
  timberCount: number;
  resolution: number;
}): number {
  const floor = agentVoxelResolution(input.timberCount);
  return Math.max(clampResolution(input.resolution), floor);
}

export function agentVoxelGridReason(timberCount: number, resolution: number): string {
  const noc = clampTimberCount(timberCount);
  const dim = clampResolution(resolution);
  if (noc >= 6) {
    return `Six timbers need a ${dim}×${dim} voxel grid; 3×3 and 4×4 rarely interlock.`;
  }
  if (noc >= 5) {
    return "Five timbers need at least a 4×4 voxel grid; 3×3 rarely has valid joints.";
  }
  if (noc >= 4) {
    return "Four timbers need a 4×4 voxel grid for enough interlocking volume; 3×3 is usually too coarse.";
  }
  return `Use a ${dim}×${dim} voxel grid.`;
}

/**
 * Recommend a voxel resolution when the gallery is empty for the current joint.
 * Prefers resolutions that have built-in default-topology seeds in the seed table.
 */
export function recommendedGalleryResolution(input: {
  timberCount: number;
  resolution: number;
}): GalleryResolutionHint {
  const noc = clampTimberCount(input.timberCount);
  const res = clampResolution(input.resolution);
  const cataloged = resolutionsWithCatalogJoints(noc);
  const seeded = cataloged.length > 0 ? cataloged : resolutionsWithDefaultSeeds(noc);

  if (seeded.length > 0) {
    if (seeded.includes(res)) {
      return {
        resolution: null,
        message:
          "No valid joints found for this topology. Click ↻ Refresh, or change timbers / orientations.",
      };
    }
    // Prefer the closest seeded resolution (ties → lower, denser catalog).
    const best = seeded.reduce((a, b) =>
      Math.abs(a - res) < Math.abs(b - res) ||
      (Math.abs(a - res) === Math.abs(b - res) && a < b)
        ? a
        : b,
    );
    return {
      resolution: best,
      message: `Built-in gallery designs for ${noc} timbers are at resolution ${seeded.join(", ")}. Try resolution ${best}.`,
    };
  }

  // No seeds for this timber count (currently 5–6): nudge resolution upward.
  if (noc >= 5) {
    if (res < 4) {
      return {
        resolution: 4,
        message:
          "Five- and six-timber joints rarely have solutions at resolution 3. Try resolution 4.",
      };
    }
    if (res < RESOLUTION_MAX) {
      return {
        resolution: RESOLUTION_MAX,
        message:
          "Still no gallery designs here. Try resolution 5 (search is slower).",
      };
    }
    return {
      resolution: null,
      message:
        "No strong valid joints in the built-in catalog for this 5–6 timber setup. Ask an agent, edit manually, or use fewer timbers.",
    };
  }

  if (res < RESOLUTION_MIN + 1) {
    return {
      resolution: 3,
      message: "Multi-timber gallery works best at resolution 3.",
    };
  }

  return {
    resolution: null,
    message:
      "No valid joints found for this topology. Click ↻ Refresh, or change timbers / orientations.",
  };
}
