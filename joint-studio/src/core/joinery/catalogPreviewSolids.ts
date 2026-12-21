/**
 * Parametric solid builders for catalog joints — both mating pieces, with cuts.
 * Dimensions come from adaptToStock / Seike / Fairham / lestrrat ratios (mm).
 * No book plate geometry.
 */

import type { AdaptedJointLayout } from "./types.js";
import {
  addBox,
  addPrism,
  mm,
  sectionAtX,
  timberOpenOffset,
  type MeshBuffers,
  type Vec3,
} from "./catalogPreviewMesh.js";
import { encodingSolidFamily } from "./japanese/encodeFromBook.js";
import {
  bridle,
  dowelJoint,
  lamelloBiscuit,
  mortiseAndTenon,
  shoulderHousing,
  throughDovetail,
} from "./catalogPreviewShopSolids.js";
import {
  igetaShikuchiSolid,
  sanpouShikuchiSolid,
  threeWayCrossingSolid,
} from "./catalogPreviewThreeWaySolids.js";
import { kanawaTsugiSolids } from "./catalogPreviewKanawa.js";
import { okkakeDaisenSolids } from "./catalogPreviewOkkake.js";
import { saoshachiSolids } from "./catalogPreviewSaoshachi.js";
import { koshikakeSolids } from "./catalogPreviewKoshikake.js";
import { ariKakeSolids } from "./catalogPreviewAriKake.js";
import { ariHozoSolids } from "./catalogPreviewAriHozo.js";
import {
  kanawaPinXsMm,
  okkakePinXsMm,
  scarfDrawPinSolids,
} from "./catalogPreviewKeys.js";
import {
  crossingDropDovetailSolids,
  dropLapSolids,
  dropScarfSolids,
  fanTenonSolids,
  housedDropTenonSolids,
  japaneseLockSolids,
  japaneseTenonSolids,
} from "./catalogPreviewJapaneseSolids.js";
import { japaneseSeatingFor } from "./japanese/japaneseSeating.js";

export interface TimberSolid {
  timber: number;
  /** Build into buffers with the given open offset. */
  draw: (b: MeshBuffers, open: Vec3) => void;
  /** Tip for T-0N label in closed pose (before open offset). */
  labelAt: Vec3;
}

function half(v: number): number {
  return v / 2;
}

/** Half-lap: each piece loses half thickness over the overlap. */
function halfLap(layout: AdaptedJointLayout): TimberSolid[] {
  const lap = mm(layout.resolvedParamsMm.lapMm ?? 30);
  const overlap = mm(layout.resolvedParamsMm.overlapMm ?? 60);
  const stock = mm(60);
  const beam = mm(140);
  return [
    {
      timber: 0,
      labelAt: [-beam - 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [-beam, -half(stock), -half(stock) + lap], [overlap / 2, half(stock), half(stock)], open);
        addBox(b, [-beam, -half(stock), -half(stock)], [-overlap / 2, half(stock), -half(stock) + lap], open);
      },
    },
    {
      timber: 1,
      labelAt: [beam + 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [-overlap / 2, -half(stock), -half(stock)], [beam, half(stock), half(stock) - lap], open);
        addBox(b, [overlap / 2, -half(stock), half(stock) - lap], [beam, half(stock), half(stock)], open);
      },
    },
  ];
}

/** Finger / box joint — interlocking rectangular fingers on both ends. */
function fingerJoint(layout: AdaptedJointLayout): TimberSolid[] {
  const finger = mm(layout.resolvedParamsMm.fingerMm ?? 20);
  const stock = mm(60);
  const beam = mm(110);
  const halfS = half(stock);
  return [
    {
      timber: 0,
      labelAt: [-beam - 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [-beam, -halfS, -halfS], [0, halfS, halfS], open);
        addBox(b, [0, -halfS, -halfS], [finger, -halfS / 3, halfS], open);
        addBox(b, [0, halfS / 3, -halfS], [finger, halfS, halfS], open);
      },
    },
    {
      timber: 1,
      labelAt: [beam + finger + 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [0, -halfS / 3, -halfS], [finger, halfS / 3, halfS], open);
        addBox(b, [finger, -halfS, -halfS], [beam + finger, halfS, halfS], open);
      },
    },
  ];
}

/** Plain scarf — both faces cut at an angle (splice = 3× thickness). */
function scarf(layout: AdaptedJointLayout): TimberSolid[] {
  const stock = mm(layout.resolvedParamsMm.thicknessMm ?? 60);
  const splice = mm(layout.resolvedParamsMm.spliceMm ?? layout.resolvedParamsMm.spliceLengthMm ?? 180);
  const beam = mm(100);
  const halfS = half(stock);
  return [
    {
      timber: 0,
      labelAt: [-beam - 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [-beam, -halfS, -halfS], [0, halfS, halfS], open);
        // Angled splice face: thick at x=0 bottom → thin at x=splice top removed
        addPrism(
          b,
          0,
          splice,
          sectionAtX(0, [
            [-halfS, -halfS],
            [halfS, -halfS],
            [halfS, halfS - 0.05],
            [-halfS, halfS - 0.05],
          ]),
          sectionAtX(splice, [
            [-halfS, -halfS],
            [halfS, -halfS],
            [halfS, -halfS + 0.05],
            [-halfS, -halfS + 0.05],
          ]),
          open,
        );
      },
    },
    {
      timber: 1,
      labelAt: [beam + splice + 0.2, 0, 0],
      draw: (b, open) => {
        addPrism(
          b,
          0,
          splice,
          sectionAtX(0, [
            [-halfS, halfS - 0.05],
            [halfS, halfS - 0.05],
            [halfS, halfS],
            [-halfS, halfS],
          ]),
          sectionAtX(splice, [
            [-halfS, -halfS + 0.05],
            [halfS, -halfS + 0.05],
            [halfS, halfS],
            [-halfS, halfS],
          ]),
          open,
        );
        addBox(b, [splice, -halfS, -halfS], [beam + splice, halfS, halfS], open);
      },
    },
  ];
}

function tongueGroove(layout: AdaptedJointLayout): TimberSolid[] {
  const tongue = mm(layout.resolvedParamsMm.tongueMm ?? 20);
  const stock = mm(60);
  const beam = mm(100);
  const halfS = half(stock);
  return [
    {
      timber: 0,
      labelAt: [-beam - 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [-beam, -halfS, -halfS], [0, halfS, halfS], open);
        addBox(b, [0, -halfS, -half(tongue)], [tongue, halfS, half(tongue)], open);
      },
    },
    {
      timber: 1,
      labelAt: [beam + 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [0, -halfS, -halfS], [beam, halfS, -half(tongue)], open);
        addBox(b, [0, -halfS, half(tongue)], [beam, halfS, halfS], open);
        addBox(b, [tongue, -halfS, -half(tongue)], [beam, halfS, half(tongue)], open);
      },
    },
  ];
}

function rabbet(layout: AdaptedJointLayout): TimberSolid[] {
  const cut = mm(layout.resolvedParamsMm.cutMm ?? 30);
  const stock = mm(60);
  const beam = mm(110);
  const halfS = half(stock);
  return [
    {
      timber: 0,
      labelAt: [-beam - 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [-beam, -halfS, -halfS + cut], [0, halfS, halfS], open);
        addBox(b, [-beam, -halfS, -halfS], [-cut, halfS, -halfS + cut], open);
      },
    },
    {
      timber: 1,
      labelAt: [beam + 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [-cut, -halfS, -halfS], [beam, halfS, halfS - cut], open);
        addBox(b, [0, -halfS, halfS - cut], [beam, halfS, halfS], open);
      },
    },
  ];
}

function scaleBook(at105: number, layout: AdaptedJointLayout): number {
  const t = layout.resolvedParamsMm.thicknessMm ?? 105;
  return (at105 * t) / 105;
}

/** Okkake — SPLICE 03 rabbeted oblique scarf with two draw pins, Y-up, centred. */
function okkake(layout: AdaptedJointLayout, opts?: { singleCentrePin?: boolean }): TimberSolid[] {
  const splice = mm(layout.resolvedParamsMm.spliceLengthMm ?? scaleBook(356, layout));
  const dx = -splice / 2;
  const beams = okkakeDaisenSolids(layout, opts).map((solid) => ({
    timber: solid.timber,
    labelAt: [solid.labelAt[0] + dx, solid.labelAt[1], solid.labelAt[2]] as [number, number, number],
    draw: (b: MeshBuffers, open: Vec3) => solid.draw(b, [open[0] + dx, open[1], open[2]]),
  }));
  return [...beams, ...scarfDrawPinSolids(layout, okkakePinXsMm(layout, !!opts?.singleCentrePin), 2)];
}

/** Kanawa — SPLICE 04 mortised rabbeted oblique splice, Y-up in the viewer. */
function kanawa(layout: AdaptedJointLayout): TimberSolid[] {
  const splice = mm(layout.resolvedParamsMm.spliceLengthMm ?? 356);
  const dx = -splice / 2;
  const beams = kanawaTsugiSolids(layout).map((solid) => ({
    timber: solid.timber,
    labelAt: [solid.labelAt[0] + dx, solid.labelAt[1], solid.labelAt[2]] as [number, number, number],
    draw: (b: MeshBuffers, open: Vec3) => solid.draw(b, [open[0] + dx, open[1], open[2]]),
  }));
  return [...beams, ...scarfDrawPinSolids(layout, kanawaPinXsMm(layout), 2)];
}

/** Pick a solid builder for the adapted layout. */
export function solidsForLayout(layout: AdaptedJointLayout): TimberSolid[] {
  const id = layout.jointTypeId;
  if (id === "european-mortise-tenon") return mortiseAndTenon(layout);
  if (id === "european-bridle") return bridle(layout);
  if (id === "european-half-lap") return halfLap(layout);
  if (id === "european-through-dovetail") return throughDovetail(layout);
  if (id === "european-finger") return fingerJoint(layout);
  if (id === "european-scarf") return scarf(layout);
  if (id === "european-tongue-groove") return tongueGroove(layout);
  if (id === "european-dowel") return dowelJoint(layout);
  if (id === "european-shoulder") return shoulderHousing(layout);
  if (id === "european-rabbet") return rabbet(layout);
  if (id === "lamello-biscuit") return lamelloBiscuit(layout);
  if (id === "jp-koshikake-kamatsugi") return koshikakeSolids(layout);
  if (id === "jp-saoshachi-tsugi") return saoshachiSolids(layout);
  if (id === "jp-ari-hozo-sashi") return ariHozoSolids(layout);
  if (id === "jp-okkake-daisen-tsugi") return okkake(layout);
  if (id === "jp-kanawa-tsugi") return kanawa(layout);
  if (id === "jp-ari-kake") return ariKakeSolids(layout);
  if (id === "jp-igeta-shikuchi") return igetaShikuchiSolid(layout);
  if (id === "jp-sanpou-shikuchi") return sanpouShikuchiSolid(layout);

  const family = encodingSolidFamily(id);
  const withLocks = (solids: TimberSolid[]) => [...solids, ...japaneseLockSolids(layout)];
  switch (family) {
    case "oblique-scarf-pin":
      return okkake(layout, { singleCentrePin: id.includes("05") || id.includes("kanawa") });
    case "oblique-scarf-key":
      return okkake(layout, { singleCentrePin: true });
    case "housed-tenon":
      return housedDropTenonSolids(layout);
    case "cross-tenon":
    case "right-angle-tenon":
    case "blind-box-tenon":
    case "axial-tenon":
    case "haunch-tenon":
    case "wedging":
    case "plug":
      return withLocks(japaneseTenonSolids(layout));
    case "fan-tenon":
      return fanTenonSolids(layout);
    case "isuka-scarf":
    case "miyajima":
    case "log-scarf":
      return withLocks(dropScarfSolids(layout));
    case "gooseneck-column":
    case "clam-column":
    case "koshikake":
      return koshikakeSolids(layout);
    case "drop-dovetail":
      return crossingDropDovetailSolids(layout);
    case "ari-kake":
      return ariKakeSolids(layout);
    case "half-lap":
      return japaneseSeatingFor(id)?.seat === "drop" ? dropLapSolids(layout) : halfLap(layout);
    case "three-way":
      return threeWayCrossingSolid(layout);
    case "saoshachi-key":
      return saoshachiSolids(layout);
    default:
      break;
  }
  if (id.includes("tsugi") || id.includes("kake")) return koshikakeSolids(layout);
  return mortiseAndTenon(layout);
}

export { timberOpenOffset };
