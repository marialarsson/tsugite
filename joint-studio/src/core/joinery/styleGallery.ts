/**
 * Group known joinery types by catalog style for the browse gallery.
 */

import { ensureEuropeanJoineryRegistered } from "./european/catalog.js";
import { ensureJapaneseJoineryRegistered } from "./japanese/catalog.js";
import { listJointTypes } from "./registry.js";
import { registerJointType, getJointType } from "./registry.js";
import { tsugiteVoxelJoint } from "./tsugiteVoxel.js";
import type { JoineryCatalogStyle, JointTypeMeta } from "./types.js";

export const JOINERY_GALLERY_STYLES: JoineryCatalogStyle[] = [
  "european",
  "japanese",
  "korean",
  "voxel",
];

export interface JoineryStyleGallerySection {
  style: JoineryCatalogStyle;
  types: JointTypeMeta[];
}

function ensureCatalog(): void {
  if (!getJointType(tsugiteVoxelJoint.meta.id)) {
    registerJointType(tsugiteVoxelJoint);
  }
  ensureJapaneseJoineryRegistered();
  ensureEuropeanJoineryRegistered();
}

/** All catalog styles with their types (Korean may be empty). */
export function joineryStyleGallery(): JoineryStyleGallerySection[] {
  ensureCatalog();
  return JOINERY_GALLERY_STYLES.map((style) => ({
    style,
    types: listJointTypes({ style }),
  }));
}
