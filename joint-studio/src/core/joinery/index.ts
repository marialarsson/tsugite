import {
  ensureEuropeanJoineryRegistered,
  resetEuropeanJoinerySeedFlag,
} from "./european/catalog.js";
import {
  ensureJapaneseJoineryRegistered,
  resetJapaneseJoinerySeedFlag,
} from "./japanese/catalog.js";
import {
  clearJointTypeRegistry,
  getJointType,
  listJointTypes,
  registerJointType,
  requireJointType,
} from "./registry.js";
import { tsugiteVoxelJoint } from "./tsugiteVoxel.js";
import type { AdaptJointInput, AdaptedJointLayout, JointTypeMeta } from "./types.js";
import type { JoineryStyleFilter } from "./registry.js";

export * from "./types.js";
export * from "./sources.js";
export {
  registerJointType,
  upsertJointType,
  getJointType,
  requireJointType,
  listJointTypes,
} from "./registry.js";
export type { JoineryStyleFilter } from "./registry.js";
export {
  ensureJapaneseJoineryRegistered,
  implementedJapaneseJoints,
} from "./japanese/catalog.js";
export {
  ensureEuropeanJoineryRegistered,
  implementedEuropeanJoints,
} from "./european/catalog.js";
export { plannedJapaneseJoints } from "./japanese/planned.js";
export {
  JAPANESE_BOOK_INVENTORY,
  bookInventoryById,
  japaneseInventoryAssemblyOpen,
} from "./japanese/bookInventory.js";
export type { BookJointEntry, BookJointRef, BookKey } from "./japanese/bookInventory.js";
export { BOOK_ENCODINGS, encodingById, solidFamilyForJointId } from "./japanese/bookEncodings.js";
export type { BookEncoding, EncodingProvenance, SolidFamily } from "./japanese/bookEncodings.js";
export { encodedJapaneseJoints, encodingSolidFamily } from "./japanese/encodeFromBook.js";
export { japaneseJointIsSplice, japaneseSeatingFor } from "./japanese/japaneseSeating.js";
export type { JapaneseLockKind, JapaneseSeating } from "./japanese/japaneseSeating.js";
export {
  FIXTURE_GOOSENECK,
  FIXTURE_KANAWA,
  FIXTURE_OKKAKE,
  FIXTURE_STEPPED_DOVETAIL,
  SUMIYOSHI_REF_THICKNESS_MM,
  fixtureParamsMm,
  scaleFromRef,
} from "./japanese/bookFixtures.js";
export type { SumiyoshiFixture } from "./japanese/bookFixtures.js";
export {
  buildJointTypeFromSource,
  ingestJointSourceFromMarkdown,
  parseJointSourceMarkdown,
} from "./jointSource.js";
export type { JointSourceNote } from "./jointSource.js";
export { joinerySchematic } from "./schematic.js";
export type { JoinerySchematic } from "./schematic.js";
export { joineryStyleGallery, JOINERY_GALLERY_STYLES } from "./styleGallery.js";
export type { JoineryStyleGallerySection } from "./styleGallery.js";
export {
  APP_DATA_JOINT_VIDEOS,
  JOINT_VIDEOS_REL_PATH,
  isAbsoluteLocalPath,
  isAllowedJointVideoExtension,
  jointVideosDocumentFromMap,
  jointVideosMapFromDocument,
  parseJointVideos,
  parseJointVideosDocument,
  readJointVideos,
  resetJointVideoFs,
  setJointVideoFs,
  validateJointVideoPath,
  writeJointVideos,
} from "./jointVideos.js";
export type {
  JointVideoFs,
  JointVideosDocument,
  JointVideosFile,
  JointVideoValidation,
} from "./jointVideos.js";
export { dowelCentersMm, dowelGridMm } from "./european/dowelLayout.js";
export {
  buildCatalogJointPreview,
  catalogOpenAxisFor,
  catalogPieceSeparation,
  emptyCatalogLineGeometry,
  meshHasAngledFaces,
} from "./catalogPreview.js";
export { ariHozoDims } from "./catalogPreviewAriHozo.js";
export type { AriHozoDims } from "./catalogPreviewAriHozo.js";
export type {
  CatalogJointPreview,
  CatalogOpenAxis,
  CatalogPreviewLabels,
} from "./catalogPreview.js";
export {
  catalogPreviewSeats,
  evaluateCatalogJoint,
} from "./catalogEvaluate.js";
export {
  catalogAssemblyPathFor,
  catalogAssemblyStepAt,
  catalogJointHasSequence,
  catalogPieceOffsetMm,
  catalogPieceOffsetScene,
} from "./catalogAssemblyPath.js";
export type {
  CatalogAssemblyKind,
  CatalogAssemblyPath,
  CatalogAssemblyStep,
  CatalogPieceMotion,
} from "./catalogAssemblyPath.js";

let coreSeeded = false;

/** Register tsugite-voxel + Japanese + European catalog (idempotent). */
export function ensureJoineryRegistry(): void {
  if (!coreSeeded) {
    if (!getJointType(tsugiteVoxelJoint.meta.id)) {
      registerJointType(tsugiteVoxelJoint);
    }
    coreSeeded = true;
  }
  ensureJapaneseJoineryRegistered();
  ensureEuropeanJoineryRegistered();
}

export function adaptJointToStock(
  jointTypeId: string,
  input: AdaptJointInput,
): AdaptedJointLayout {
  ensureJoineryRegistry();
  return requireJointType(jointTypeId).adaptToStock(input);
}

export function listJoineryCatalog(filter?: {
  family?: JointTypeMeta["family"];
  status?: JointTypeMeta["status"];
  style?: JoineryStyleFilter;
}): JointTypeMeta[] {
  ensureJoineryRegistry();
  return listJointTypes(filter);
}

/** Vitest helper — wipe and allow re-seed. */
export function resetJoineryRegistryForTests(): void {
  clearJointTypeRegistry();
  resetJapaneseJoinerySeedFlag();
  resetEuropeanJoinerySeedFlag();
  coreSeeded = false;
}
