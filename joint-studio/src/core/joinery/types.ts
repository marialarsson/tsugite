/**
 * Joinery plugin contract (FEATURE_DESCRIPTION §12.3).
 * Phase-1 ships `tsugite-voxel`; Japanese parametric joints are a second family
 * that adapt cut dimensions to workpiece stock sizes.
 */

/** Bibliographic or upstream credit — never store copyrighted plate content. */
export interface SourceCitation {
  kind: "openscad-repo" | "book" | "internal";
  title: string;
  /** Author / org when known */
  author?: string;
  url?: string;
  /** Optional page/section hint for implementers (not displayed as copied text) */
  note?: string;
  license?: string;
}

export type JointFamily = "tsugite-voxel" | "japanese-parametric" | "european-shop";

/** Tradition / studio style for the joinery catalog gallery. */
export type JoineryCatalogStyle = "european" | "japanese" | "korean" | "voxel";

/** Topology role of a timber in a classical joint. */
export type JointMemberRole =
  | "male"
  | "female"
  | "x-bar"
  | "y-bar"
  | "z-bar"
  | "through"
  | "stopper";

/** One rectangular stock bar the joint is cut into. */
export interface StockPiece {
  id: string;
  /** Cross-section width (mm), typically across the joint face. */
  widthMm: number;
  /** Cross-section thickness (mm). */
  thicknessMm: number;
  /** Overall length of the workpiece (mm). */
  lengthMm: number;
  /** Optional role hint; otherwise assigned by the joint type. */
  role?: JointMemberRole;
}

export interface DimensionLabel {
  name: string;
  valueMm: number;
}

export type MarkingKind = "rect" | "line" | "circle" | "poly";

/** 2D mark on a face, in face-local millimetres from a corner origin. */
export interface MarkingPrimitive {
  kind: MarkingKind;
  points: Array<[number, number]>;
  /** Cut / pocket depth into the face when applicable */
  depthMm?: number;
  label?: string;
}

export type StockFaceId =
  | "end-a"
  | "end-b"
  | "face-width"
  | "face-thickness"
  | "top"
  | "bottom";

export interface FaceMarkingLayout {
  face: StockFaceId;
  /** Face rectangle size [u, v] in mm */
  sizeMm: [number, number];
  marks: MarkingPrimitive[];
  dimensions: DimensionLabel[];
}

export interface AdaptedPieceLayout {
  stockId: string;
  role: JointMemberRole;
  faces: FaceMarkingLayout[];
}

/**
 * Result of adapting a parametric joint to given stock:
 * absolute mm parameters + face layouts for marking/cutting.
 */
export interface AdaptedJointLayout {
  jointTypeId: string;
  family: JointFamily;
  resolvedParamsMm: Record<string, number>;
  pieces: AdaptedPieceLayout[];
  notes: string[];
  sources: SourceCitation[];
  /** Out-of-range stock: geometry is not squashed. */
  issues?: Array<{ id: string; message: string }>;
}

/** How catalog Open/close separates pieces (matches assembly). */
export type JointAssemblyOpen = "x" | "y" | "drop" | "explode3";

export interface JointTypeMeta {
  id: string;
  family: JointFamily;
  /** Catalog gallery tab: European / Japanese / Korean / Voxel. */
  style: JoineryCatalogStyle;
  nameEn: string;
  nameJa: string;
  /** shikuchi = angled/meeting; tsugite = end-to-end splice; others = European shop families */
  category:
    | "shikuchi"
    | "tsugite"
    | "voxel"
    | "mortise"
    | "shoulder"
    | "lap"
    | "bridle"
    | "dovetail"
    | "finger"
    | "scarf"
    | "dowel"
    | "tongue"
    | "rabbet"
    | "biscuit";
  memberCount: number;
  /** Implementation readiness */
  status: "implemented" | "planned";
  description: string;
  sources: SourceCitation[];
  /** Required stock inputs (by role) when adapting */
  stockRoles: JointMemberRole[];
  /** Legal square-section range from the source note (mm), when known. */
  minStockMm?: number;
  maxStockMm?: number;
  /**
   * Assembly open axis for catalog animation (from the book note).
   * Drop-in splices must not pull apart along the beam.
   */
  assemblyOpen?: JointAssemblyOpen;
  /** How the joint opens/closes — English phrase key for the detail panel. */
  assemblyNote?: string;
  /**
   * Absolute path on this machine to a local hand-cut video (.mp4 / .mov), or empty/null.
   * Stored in app data (`joinery/videos.json`), never committed to the repo.
   */
  videoPath?: string | null;
}

export interface AdaptJointInput {
  stock: StockPiece[];
  /** Optional overrides (e.g. leewayMm, wingMm) after stock adaptation */
  overrides?: Record<string, number>;
}

/**
 * Registered joinery type. Voxel Tsugite uses HostSession path today;
 * Japanese types implement `adaptToStock` for marking layouts.
 */
export interface JointType {
  meta: JointTypeMeta;
  /**
   * Scale joint cut dimensions to the given workpieces and produce
   * per-face marking layouts (dimensions drawn onto the pieces).
   */
  adaptToStock(input: AdaptJointInput): AdaptedJointLayout;
}
