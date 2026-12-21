/**
 * Assembly path for a catalog joint: the motion a joiner uses to seat the pieces.
 * Straight slides stay for joints that really assemble by one slide.
 * Sequences play on the open slider: 0 seated, 1 fully apart, reverse is assembly.
 * Offsets in this module are millimetres on viewer axes (Y up).
 */

import { mm, type CatalogOpenAxis, type Vec3 } from "./catalogPreviewMesh.js";
import { encodingSolidFamily } from "./japanese/encodeFromBook.js";
import { japaneseInventoryAssemblyOpen } from "./japanese/bookInventory.js";
import { japaneseSeatingFor } from "./japanese/japaneseSeating.js";
import type { AdaptedJointLayout } from "./types.js";

export type CatalogAssemblyKind = "straight" | "sequence";

export interface CatalogPieceMotion {
  timber: number;
  /** Slider window while opening, 0 seated … 1 apart. */
  from: number;
  to: number;
  /** Offset at the end of this window, millimetres, viewer axes. */
  openOffsetMm: Vec3;
}

export interface CatalogAssemblyStep {
  from: number;
  to: number;
  /** English phrase key for the step. */
  note: string;
  movers: number[];
}

export interface CatalogAssemblyPath {
  jointTypeId: string;
  kind: CatalogAssemblyKind;
  steps: CatalogAssemblyStep[];
  motions: CatalogPieceMotion[];
}

const SLIDE_MM = 48;
const DROP_LIFT_MM = 160;
const DROP_EASE_MM = 40;
const KANAWA_LIFT_MM = 80;
const KEY_PULL_MM = 90;

function axisFor(jointTypeId: string): CatalogOpenAxis {
  if (jointTypeId === "european-shoulder" || jointTypeId === "european-through-dovetail") return "drop";
  return japaneseSeatingFor(jointTypeId)?.seat ?? japaneseInventoryAssemblyOpen(jointTypeId) ?? "x";
}

function familyOf(jointTypeId: string): string | null {
  if (jointTypeId === "jp-sanpou-shikuchi" || jointTypeId === "jp-igeta-shikuchi") {
    return "three-way";
  }
  if (jointTypeId === "jp-okkake-daisen-tsugi" || jointTypeId === "jp-kanawa-tsugi") {
    return jointTypeId === "jp-kanawa-tsugi" ? "kanawa" : "okkake";
  }
  if (jointTypeId === "jp-saoshachi-tsugi") return "saoshachi-key";
  if (jointTypeId === "lamello-biscuit") return "lamello";
  return encodingSolidFamily(jointTypeId) ?? null;
}

function stockMm(layout?: AdaptedJointLayout | null): number {
  return layout?.resolvedParamsMm.thicknessMm ?? layout?.resolvedParamsMm.sizeMm ?? 60;
}

function slideClearMm(layout?: AdaptedJointLayout | null): number {
  return Math.max(SLIDE_MM, stockMm(layout) + 24);
}

function dropClearMm(layout?: AdaptedJointLayout | null): number {
  return Math.max(DROP_LIFT_MM, stockMm(layout) + 40);
}

function straightMotions(
  jointTypeId: string,
  layout?: AdaptedJointLayout | null,
): CatalogPieceMotion[] {
  const axis = axisFor(jointTypeId);
  const slide = slideClearMm(layout);
  const lift = jointTypeId === "jp-kanawa-tsugi" ? KANAWA_LIFT_MM : dropClearMm(layout);
  if (axis === "drop") {
    return [
      { timber: 0, from: 0, to: 1, openOffsetMm: [0, lift, 0] },
      { timber: 1, from: 0, to: 1, openOffsetMm: [0, -DROP_EASE_MM, 0] },
    ];
  }
  if (axis === "explode3") {
    return [
      { timber: 0, from: 0, to: 1, openOffsetMm: [-slide, 0, 0] },
      { timber: 1, from: 0, to: 1, openOffsetMm: [0, slide, 0] },
      { timber: 2, from: 0, to: 1, openOffsetMm: [0, 0, slide] },
    ];
  }
  if (axis === "y") {
    return [
      { timber: 0, from: 0, to: 1, openOffsetMm: [0, -slide, 0] },
      { timber: 1, from: 0, to: 1, openOffsetMm: [0, slide, 0] },
    ];
  }
  return [
    { timber: 0, from: 0, to: 1, openOffsetMm: [-slide, 0, 0] },
    { timber: 1, from: 0, to: 1, openOffsetMm: [slide, 0, 0] },
  ];
}

function sanpouTravelMm(layout?: AdaptedJointLayout | null): {
  postSlideMm: number;
  beamLiftMm: number;
  beamSlideMm: number;
} {
  const side = layout?.resolvedParamsMm.sideMm ?? layout?.resolvedParamsMm.sizeMm ?? 60;
  const wing = Math.max(layout?.resolvedParamsMm.wingMm ?? 120, side);
  return {
    postSlideMm: wing + side,
    beamLiftMm: side + DROP_EASE_MM,
    beamSlideMm: side + DROP_EASE_MM,
  };
}

function threeWayPath(
  jointTypeId: string,
  layout?: AdaptedJointLayout | null,
): CatalogAssemblyPath {
  const sanpou = jointTypeId === "jp-sanpou-shikuchi";
  const travel = sanpouTravelMm(layout);
  const size = layout?.resolvedParamsMm.sizeMm ?? layout?.resolvedParamsMm.sideMm ?? 60;
  const wellCurbSlide = Math.max(size * 2, 120) + size + 24;
  return {
    jointTypeId,
    kind: "sequence",
    steps: [
      {
        from: 0,
        to: 0.38,
        note: sanpou
          ? "Slide the post out of the housing."
          : "Withdraw the last beam from the crossing.",
        movers: sanpou ? [1] : [2],
      },
      {
        from: 0.38,
        to: 0.68,
        note: sanpou
          ? "Lift the crossing beam off the half-lap."
          : "Withdraw the second beam from the post.",
        movers: sanpou ? [2] : [0],
      },
      {
        from: 0.68,
        to: 1,
        note: sanpou
          ? "Draw the first beam clear of the meeting."
          : "Lift the post clear of the crossing.",
        movers: sanpou ? [0] : [1],
      },
    ],
    motions: sanpou
      ? [
          { timber: 1, from: 0, to: 0.38, openOffsetMm: [travel.postSlideMm, 0, 0] },
          { timber: 2, from: 0.38, to: 0.68, openOffsetMm: [0, travel.beamLiftMm, 0] },
          { timber: 0, from: 0.68, to: 1, openOffsetMm: [-travel.beamSlideMm, 0, 0] },
        ]
      : [
          { timber: 2, from: 0, to: 0.33, openOffsetMm: [0, 0, wellCurbSlide] },
          { timber: 0, from: 0.33, to: 0.66, openOffsetMm: [-wellCurbSlide, 0, 0] },
          { timber: 1, from: 0.66, to: 1, openOffsetMm: [0, wellCurbSlide, 0] },
        ],
  };
}

function keyedDropPath(
  jointTypeId: string,
  opts: { pins: number[]; liftMm: number; axialMm?: number },
): CatalogAssemblyPath {
  const pinMovers = opts.pins;
  const pinPull = Math.max(KEY_PULL_MM, opts.liftMm + 120);
  const motions: CatalogPieceMotion[] = pinMovers.map((timber) => ({
    timber,
    from: 0,
    to: 0.22,
    openOffsetMm: [0, pinPull, 0] as Vec3,
  }));
  const steps: CatalogAssemblyStep[] = [
    {
      from: 0,
      to: 0.22,
      note: pinMovers.length > 1 ? "Draw the pins out of the scarf." : "Draw the key out of the scarf.",
      movers: pinMovers,
    },
  ];
  let beamFrom = 0.22;
  if (opts.axialMm && opts.axialMm > 0) {
    motions.push({
      timber: 0,
      from: 0.22,
      to: 0.48,
      openOffsetMm: [-opts.axialMm, 0, 0],
    });
    steps.push({
      from: 0.22,
      to: 0.48,
      note: "Shift the upper timber along the scarf to free the rabbets.",
      movers: [0],
    });
    beamFrom = 0.48;
  }
  motions.push(
    { timber: 0, from: beamFrom, to: 1, openOffsetMm: [0, opts.liftMm, 0] },
    { timber: 1, from: beamFrom, to: 1, openOffsetMm: [0, -DROP_EASE_MM, 0] },
  );
  steps.push({
    from: beamFrom,
    to: 1,
    note: "Lift the upper timber off the scarf seat.",
    movers: [0, 1],
  });
  return { jointTypeId, kind: "sequence", steps, motions };
}

function saoshachiPath(
  jointTypeId: string,
  layout?: AdaptedJointLayout | null,
): CatalogAssemblyPath {
  const size = layout?.resolvedParamsMm.sizeMm ?? 60;
  const overlap = layout?.resolvedParamsMm.overlapMm ?? size * 2;
  const slide = overlap / 2 + 28;
  const keyPull = Math.max(KEY_PULL_MM, size + 30);
  return {
    jointTypeId,
    kind: "sequence",
    steps: [
      {
        from: 0,
        to: 0.32,
        note: "Withdraw the angled stopper keys.",
        movers: [2, 3],
      },
      {
        from: 0.32,
        to: 1,
        note: "Draw the tongue out of the socket.",
        movers: [0, 1],
      },
    ],
    motions: [
      { timber: 2, from: 0, to: 0.32, openOffsetMm: [keyPull, 0, 0] },
      { timber: 3, from: 0, to: 0.32, openOffsetMm: [-keyPull, 0, 0] },
      { timber: 0, from: 0.32, to: 1, openOffsetMm: [0, -slide, 0] },
      { timber: 1, from: 0.32, to: 1, openOffsetMm: [0, slide, 0] },
    ],
  };
}

function lockNote(lock: "pin" | "key" | "wedge" | "plug", count: number): string {
  if (lock === "pin") return count > 1 ? "Draw the pins out of the scarf." : "Draw the pin out of the scarf.";
  if (lock === "wedge") return "Draw the wedges out of the tenon.";
  if (lock === "plug") return "Draw the plugs out of the tenon.";
  return "Draw the key out of the tenon.";
}

/** Withdraw the lock, then seat or unseat the timbers on the path the cut allows. */
function lockedPath(
  jointTypeId: string,
  layout?: AdaptedJointLayout | null,
): CatalogAssemblyPath {
  const seating = japaneseSeatingFor(jointTypeId)!;
  const lockCount = seating.lockCount;
  const lock = seating.lock!;
  const lockPull = seating.seat === "drop" ? Math.max(KEY_PULL_MM, dropClearMm(layout) + 60) : KEY_PULL_MM;
  const lockMotions: CatalogPieceMotion[] = Array.from({ length: lockCount }, (_, i) => ({
    timber: 2 + i,
    from: 0,
    to: 0.28,
    openOffsetMm: [0, lockPull, 0] as Vec3,
  }));
  const timberMotions = straightMotions(jointTypeId, layout).map((motion) => ({
    ...motion,
    from: 0.28,
    to: 1,
  }));
  return {
    jointTypeId,
    kind: "sequence",
    steps: [
      {
        from: 0,
        to: 0.28,
        note: lockNote(lock, lockCount),
        movers: lockMotions.map((motion) => motion.timber),
      },
      {
        from: 0.28,
        to: 1,
        note:
          seating.seat === "drop"
            ? "Lift the upper timber off the scarf seat."
            : "Slide the pieces apart on the assembly axis.",
        movers: timberMotions.map((motion) => motion.timber),
      },
    ],
    motions: [...lockMotions, ...timberMotions],
  };
}

function lamelloPath(jointTypeId: string): CatalogAssemblyPath {
  return {
    jointTypeId,
    kind: "sequence",
    steps: [
      {
        from: 0,
        to: 0.62,
        note: "Separate the boards along the meeting.",
        movers: [0, 1],
      },
      {
        from: 0.62,
        to: 1,
        note: "Withdraw the biscuits from the slots.",
        movers: [2],
      },
    ],
    motions: [
      { timber: 0, from: 0, to: 0.62, openOffsetMm: [-SLIDE_MM, 0, 0] },
      { timber: 1, from: 0, to: 0.62, openOffsetMm: [SLIDE_MM, 0, 0] },
      { timber: 2, from: 0.62, to: 1, openOffsetMm: [0, SLIDE_MM, 0] },
    ],
  };
}

function axialGapMm(layout?: AdaptedJointLayout | null): number {
  const t = layout?.resolvedParamsMm.thicknessMm ?? 105;
  return layout?.resolvedParamsMm.axialGapMm ?? (t * 20) / 105;
}

/** Path the open slider plays for this catalog joint. */
export function catalogAssemblyPathFor(
  jointTypeId: string,
  layout?: AdaptedJointLayout | null,
): CatalogAssemblyPath {
  const family = familyOf(jointTypeId);
  if (family === "three-way") return threeWayPath(jointTypeId, layout);
  if (family === "kanawa" || jointTypeId === "jp-kanawa-tsugi") {
    return keyedDropPath(jointTypeId, {
      pins: [2],
      liftMm: KANAWA_LIFT_MM,
      axialMm: axialGapMm(layout),
    });
  }
  if (family === "okkake" || family === "oblique-scarf-pin" || family === "oblique-scarf-key") {
    const twoPins =
      jointTypeId === "jp-okkake-daisen-tsugi" ||
      (family === "oblique-scarf-pin" && !jointTypeId.includes("05"));
    return keyedDropPath(jointTypeId, {
      pins: twoPins ? [2, 3] : [2],
      liftMm: KANAWA_LIFT_MM,
    });
  }
  if (family === "saoshachi-key") return saoshachiPath(jointTypeId, layout);
  if (family === "lamello") return lamelloPath(jointTypeId);

  const seating = japaneseSeatingFor(jointTypeId);
  if (seating?.lock) return lockedPath(jointTypeId, layout);

  const motions = straightMotions(jointTypeId, layout);
  const drop = axisFor(jointTypeId) === "drop";
  return {
    jointTypeId,
    kind: "straight",
    steps: [
      {
        from: 0,
        to: 1,
        note: drop ? "Lift the male off the open seat." : "Slide the pieces apart on the assembly axis.",
        movers: motions.map((m) => m.timber),
      },
    ],
    motions,
  };
}

function windowProgress(ratio: number, from: number, to: number): number {
  if (ratio <= from) return 0;
  if (ratio >= to) return 1;
  const span = to - from;
  return span <= 1e-9 ? 1 : (ratio - from) / span;
}

/** Piece offset in millimetres at this opening. */
export function catalogPieceOffsetMm(
  path: CatalogAssemblyPath,
  timber: number,
  openRatio: number,
): Vec3 {
  if (openRatio <= 0) return [0, 0, 0];
  const out: Vec3 = [0, 0, 0];
  for (const motion of path.motions) {
    if (motion.timber !== timber) continue;
    const t = windowProgress(openRatio, motion.from, motion.to);
    out[0] += motion.openOffsetMm[0] * t;
    out[1] += motion.openOffsetMm[1] * t;
    out[2] += motion.openOffsetMm[2] * t;
  }
  return out;
}

/** Same offset in scene units for the preview mesh. */
export function catalogPieceOffsetScene(
  path: CatalogAssemblyPath,
  timber: number,
  openRatio: number,
): Vec3 {
  const o = catalogPieceOffsetMm(path, timber, openRatio);
  return [mm(o[0]), mm(o[1]), mm(o[2])];
}

/** Step under the slider at this opening, or the seated pose. */
export function catalogAssemblyStepAt(
  path: CatalogAssemblyPath,
  openRatio: number,
): CatalogAssemblyStep | null {
  if (openRatio <= 0) return null;
  for (const step of path.steps) {
    if (openRatio <= step.to + 1e-9) return step;
  }
  return path.steps[path.steps.length - 1] ?? null;
}

/** True when this catalog joint needs more than one straight slide. */
export function catalogJointHasSequence(jointTypeId: string): boolean {
  return catalogAssemblyPathFor(jointTypeId).kind === "sequence";
}
