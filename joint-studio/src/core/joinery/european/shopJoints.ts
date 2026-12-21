/**
 * Extra European shop joints (Fairham / epic 17 ratios).
 * Kept separate from mortise-tenon and shoulder so catalog.ts stays readable.
 */

import { biscuitCentersMm, lamelloBiscuitFor } from "../../structure/sheetJoint.js";
import { dim, faceLayout, rect } from "../marking.js";
import { assignRoles, minCrossSectionMm, roundMm } from "../stock.js";
import type { AdaptJointInput, AdaptedJointLayout, JointType, JointTypeMeta, SourceCitation } from "../types.js";
import { dowelCentersMm, dowelGridMm } from "./dowelLayout.js";
import { SOURCE_GUTENBERG_WOODWORK, SOURCE_LAMELLO, SOURCE_SHOP_DOWEL } from "./sources.js";

function shopJoint(
  meta: Omit<JointTypeMeta, "family" | "style" | "status" | "sources"> & {
    sources?: SourceCitation[];
  },
  adapt: (input: AdaptJointInput) => AdaptedJointLayout,
): JointType {
  return {
    meta: {
      ...meta,
      family: "european-shop",
      style: "european",
      status: "implemented",
      sources: meta.sources ?? [SOURCE_GUTENBERG_WOODWORK],
    },
    adaptToStock: adapt,
  };
}

function twoPieces(input: AdaptJointInput) {
  return assignRoles(input.stock, ["male", "female"]);
}

/** Halved / half-lap — each piece loses thickness/2 over the overlap (Fairham). */
export const europeanHalfLapJoint = shopJoint(
  {
    id: "european-half-lap",
    nameEn: "Half lap",
    nameJa: "相欠き",
    category: "lap",
    memberCount: 2,
    description:
      "European half lap: each piece is cut away by half its thickness over the overlap. Fairham / shop rule.",
    stockRoles: ["male", "female"],
  },
  (input) => {
    const pieces = twoPieces(input);
    const male = pieces.find((p) => p.role === "male")!;
    const female = pieces.find((p) => p.role === "female")!;
    const lapMm = roundMm(Math.min(male.thicknessMm, female.thicknessMm) / 2);
    const overlapMm = roundMm(Math.min(male.widthMm, female.widthMm));
    return {
      jointTypeId: "european-half-lap",
      family: "european-shop",
      resolvedParamsMm: { lapMm, overlapMm },
      pieces: pieces.map((p) => ({
        stockId: p.id,
        role: p.role!,
        faces: [
          faceLayout(
            "face-width",
            [p.lengthMm, p.thicknessMm],
            [rect(0, 0, overlapMm, lapMm, { depthMm: overlapMm, label: "lap" })],
            [dim("lap", lapMm), dim("overlap", overlapMm)],
          ),
        ],
      })),
      notes: ["Halved joint: remove half the thickness on each piece over the meeting (Fairham)."],
      sources: [SOURCE_GUTENBERG_WOODWORK],
    };
  },
);

/** Bridle — tongue and cheeks each one third of thickness (Fairham). */
export const europeanBridleJoint = shopJoint(
  {
    id: "european-bridle",
    nameEn: "Bridle",
    nameJa: "差し込みほぞ",
    category: "bridle",
    memberCount: 2,
    description:
      "European bridle: tongue thickness = stock thickness / 3; cheeks equal. Fairham.",
    stockRoles: ["male", "female"],
  },
  (input) => {
    const pieces = twoPieces(input);
    const male = pieces.find((p) => p.role === "male")!;
    const governing = roundMm(minCrossSectionMm(male));
    const tongueMm = roundMm(governing / 3);
    const cheekMm = tongueMm;
    const depthMm = roundMm(pieces.find((p) => p.role === "female")!.widthMm);
    return {
      jointTypeId: "european-bridle",
      family: "european-shop",
      resolvedParamsMm: { tongueMm, cheekMm, depthMm },
      pieces: [
        {
          stockId: male.id,
          role: "male",
          faces: [
            faceLayout(
              "end-a",
              [male.widthMm, male.thicknessMm],
              [rect(cheekMm, 0, tongueMm, male.thicknessMm, { depthMm, label: "tongue" })],
              [dim("tongue", tongueMm), dim("cheek", cheekMm)],
            ),
          ],
        },
        {
          stockId: pieces.find((p) => p.role === "female")!.id,
          role: "female",
          faces: [
            faceLayout(
              "face-width",
              [pieces.find((p) => p.role === "female")!.lengthMm, male.thicknessMm],
              [rect(0, cheekMm, depthMm, tongueMm, { depthMm: male.widthMm, label: "slot" })],
              [dim("slot", tongueMm)],
            ),
          ],
        },
      ],
      notes: ["Bridle: divide thickness into three equal parts (Fairham)."],
      sources: [SOURCE_GUTENBERG_WOODWORK],
    };
  },
);

/** Through dovetail — softwood slope 1:6 (common shop / Fairham). */
export const europeanThroughDovetailJoint = shopJoint(
  {
    id: "european-through-dovetail",
    nameEn: "Through dovetail",
    assemblyOpen: "drop",
    assemblyNote: "Slide the dovetail tail vertically out of the flared socket (perpendicular to the flare).",
    nameJa: "通し蟻",
    category: "dovetail",
    memberCount: 2,
    description:
      "European through dovetail: softwood slope 1:6 across the board width. Shop / Fairham rule.",
    stockRoles: ["male", "female"],
  },
  (input) => {
    const pieces = twoPieces(input);
    const male = pieces.find((p) => p.role === "male")!;
    const thicknessMm = roundMm(male.thicknessMm);
    const pinBaseMm = roundMm(thicknessMm / 3);
    const slopeRunMm = roundMm(thicknessMm / 6);
    return {
      jointTypeId: "european-through-dovetail",
      family: "european-shop",
      resolvedParamsMm: { thicknessMm, pinBaseMm, slopeRunMm, slopeRatio: 6 },
      pieces: pieces.map((p) => ({
        stockId: p.id,
        role: p.role!,
        faces: [
          faceLayout(
            "end-a",
            [p.widthMm, thicknessMm],
            [
              rect(slopeRunMm, 0, pinBaseMm, thicknessMm, {
                depthMm: thicknessMm,
                label: p.role === "male" ? "tail" : "pin socket",
              }),
            ],
            [dim("pin base", pinBaseMm), dim("1:6 run", slopeRunMm)],
          ),
        ],
      })),
      notes: ["Through dovetail softwood slope 1:6 (shop / Fairham)."],
      sources: [SOURCE_GUTENBERG_WOODWORK],
    };
  },
);

/** Finger / box joint — finger width equals stock thickness. */
export const europeanFingerJoint = shopJoint(
  {
    id: "european-finger",
    nameEn: "Finger joint",
    nameJa: "フィンガー",
    category: "finger",
    memberCount: 2,
    description:
      "European finger (box) joint: finger width equals stock thickness. Shop rule.",
    stockRoles: ["male", "female"],
  },
  (input) => {
    const pieces = twoPieces(input);
    const male = pieces.find((p) => p.role === "male")!;
    const fingerMm = roundMm(minCrossSectionMm(male));
    return {
      jointTypeId: "european-finger",
      family: "european-shop",
      resolvedParamsMm: { fingerMm },
      pieces: pieces.map((p) => ({
        stockId: p.id,
        role: p.role!,
        faces: [
          faceLayout(
            "end-a",
            [p.widthMm, p.thicknessMm],
            [rect(0, 0, fingerMm, p.thicknessMm, { depthMm: fingerMm, label: "finger" })],
            [dim("finger", fingerMm)],
          ),
        ],
      })),
      notes: ["Finger width equals stock thickness (box joint shop rule)."],
      sources: [SOURCE_GUTENBERG_WOODWORK],
    };
  },
);

/** Plain scarf — splice length = 3× thickness (common carpentry rule). */
export const europeanScarfJoint = shopJoint(
  {
    id: "european-scarf",
    nameEn: "Scarf splice",
    nameJa: "斜め継ぎ",
    category: "scarf",
    memberCount: 2,
    description:
      "European plain scarf: splice length = 3× thickness. Common carpentry / Fairham-related shop rule.",
    stockRoles: ["male", "female"],
  },
  (input) => {
    const pieces = twoPieces(input);
    const male = pieces.find((p) => p.role === "male")!;
    const thicknessMm = roundMm(minCrossSectionMm(male));
    const spliceMm = roundMm(thicknessMm * 3);
    return {
      jointTypeId: "european-scarf",
      family: "european-shop",
      resolvedParamsMm: { thicknessMm, spliceMm },
      pieces: pieces.map((p) => ({
        stockId: p.id,
        role: p.role!,
        faces: [
          faceLayout(
            "face-width",
            [p.lengthMm, thicknessMm],
            [rect(0, 0, spliceMm, thicknessMm, { label: "scarf face" })],
            [dim("splice", spliceMm)],
          ),
        ],
      })),
      notes: ["Plain scarf length about three times the timber thickness."],
      sources: [SOURCE_GUTENBERG_WOODWORK],
    };
  },
);

/** Sheet dowels — epic 17 system. */
export const europeanDowelJoint = shopJoint(
  {
    id: "european-dowel",
    nameEn: "Dowel joint",
    nameJa: "ダボ",
    category: "dowel",
    memberCount: 2,
    description:
      "European dowels: Ø8 mm. 30 mm from each edge when the face allows, otherwise the inset and the count that still fit, at least 32 mm apart and no more than 120 mm.",
    stockRoles: ["male", "female"],
    sources: [SOURCE_SHOP_DOWEL],
  },
  (input) => {
    const pieces = twoPieces(input);
    const diameterMm = 8;
    const male = pieces.find((p) => p.role === "male")!;
    const grid = dowelGridMm(male.widthMm, male.thicknessMm, diameterMm);
    const along = dowelCentersMm(male.widthMm, diameterMm);
    const insetMm = along[0] ?? male.widthMm / 2;
    return {
      jointTypeId: "european-dowel",
      family: "european-shop",
      resolvedParamsMm: {
        diameterMm,
        insetMm: roundMm(insetMm),
        count: grid.length,
      },
      pieces: pieces.map((p) => ({
        stockId: p.id,
        role: p.role!,
        faces: [
          faceLayout(
            "end-a",
            [p.widthMm, p.thicknessMm],
            dowelGridMm(p.widthMm, p.thicknessMm, diameterMm).map((hole) =>
              rect(hole.yMm - diameterMm / 2, hole.zMm - diameterMm / 2, diameterMm, diameterMm, {
                depthMm: diameterMm * 2,
                label: "dowel",
              }),
            ),
            [dim("Ø", diameterMm), dim("dowels", grid.length)],
          ),
        ],
      })),
      notes: [SOURCE_SHOP_DOWEL.title],
      sources: [SOURCE_SHOP_DOWEL],
    };
  },
);

/** Tongue and groove — tongue = thickness/3 (Fairham). */
export const europeanTongueGrooveJoint = shopJoint(
  {
    id: "european-tongue-groove",
    nameEn: "Tongue and groove",
    nameJa: "本実",
    category: "tongue",
    memberCount: 2,
    description:
      "European tongue and groove: tongue thickness = stock thickness / 3. Fairham.",
    stockRoles: ["male", "female"],
  },
  (input) => {
    const pieces = twoPieces(input);
    const male = pieces.find((p) => p.role === "male")!;
    const tongueMm = roundMm(male.thicknessMm / 3);
    const depthMm = roundMm(tongueMm);
    return {
      jointTypeId: "european-tongue-groove",
      family: "european-shop",
      resolvedParamsMm: { tongueMm, depthMm },
      pieces: [
        {
          stockId: male.id,
          role: "male",
          faces: [
            faceLayout(
              "end-a",
              [male.widthMm, male.thicknessMm],
              [
                rect(0, (male.thicknessMm - tongueMm) / 2, depthMm, tongueMm, {
                  depthMm,
                  label: "tongue",
                }),
              ],
              [dim("tongue", tongueMm)],
            ),
          ],
        },
        {
          stockId: pieces.find((p) => p.role === "female")!.id,
          role: "female",
          faces: [
            faceLayout(
              "end-a",
              [pieces.find((p) => p.role === "female")!.widthMm, male.thicknessMm],
              [
                rect(0, (male.thicknessMm - tongueMm) / 2, depthMm, tongueMm, {
                  depthMm,
                  label: "groove",
                }),
              ],
              [dim("groove", tongueMm)],
            ),
          ],
        },
      ],
      notes: ["Tongue about one third of the board thickness (Fairham)."],
      sources: [SOURCE_GUTENBERG_WOODWORK],
    };
  },
);

/** Rabbet / rebate — depth and width = thickness/2. */
export const europeanRabbetJoint = shopJoint(
  {
    id: "european-rabbet",
    nameEn: "Rabbet",
    nameJa: "切り欠き",
    category: "rabbet",
    memberCount: 2,
    description:
      "European rabbet (rebate): depth and width = stock thickness / 2. Shop rule.",
    stockRoles: ["male", "female"],
  },
  (input) => {
    const pieces = twoPieces(input);
    const male = pieces.find((p) => p.role === "male")!;
    const cutMm = roundMm(male.thicknessMm / 2);
    return {
      jointTypeId: "european-rabbet",
      family: "european-shop",
      resolvedParamsMm: { cutMm },
      pieces: pieces.map((p) => ({
        stockId: p.id,
        role: p.role!,
        faces: [
          faceLayout(
            "end-a",
            [p.widthMm, p.thicknessMm],
            [rect(0, 0, cutMm, cutMm, { depthMm: cutMm, label: "rabbet" })],
            [dim("rabbet", cutMm)],
          ),
        ],
      })),
      notes: ["Rabbet depth and width half the stock thickness."],
      sources: [SOURCE_GUTENBERG_WOODWORK],
    };
  },
);

/** Lamello biscuit — same joint as a biscuit. Size from the published Lamello set. */
export const lamelloBiscuitJoint = shopJoint(
  {
    id: "lamello-biscuit",
    nameEn: "Lamello biscuit",
    nameJa: "ラメロ",
    category: "biscuit",
    memberCount: 2,
    description:
      "Lamello biscuit: the largest published biscuit the board can hold, repeated along the edge so each biscuit fits. The same joint as a biscuit.",
    stockRoles: ["male", "female"],
    sources: [SOURCE_LAMELLO],
  },
  (input): AdaptedJointLayout => {
    const pieces = twoPieces(input);
    const male = pieces.find((p) => p.role === "male")!;
    const boardMm = roundMm(Math.min(male.thicknessMm, male.widthMm));
    const edgeMm = roundMm(Math.max(male.lengthMm, male.widthMm));
    const biscuit = lamelloBiscuitFor(boardMm, edgeMm);
    if (!biscuit) {
      return {
        jointTypeId: "lamello-biscuit",
        family: "european-shop",
        resolvedParamsMm: { boardMm, edgeMm, count: 0 },
        pieces: [],
        notes: [],
        sources: [SOURCE_LAMELLO],
        issues: [
          {
            id: "biscuit-does-not-fit",
            message: `No Lamello biscuit fits a ${boardMm} mm board on a ${edgeMm} mm edge.`,
          },
        ],
      };
    }
    const centers = biscuitCentersMm(edgeMm, biscuit);
    return {
      jointTypeId: "lamello-biscuit",
      family: "european-shop",
      resolvedParamsMm: {
        boardMm,
        edgeMm,
        biscuitLengthMm: biscuit.lengthMm,
        biscuitWidthMm: biscuit.widthMm,
        biscuitThicknessMm: biscuit.thicknessMm,
        depthMm: biscuit.depthMm,
        count: centers.length,
      },
      pieces: pieces.map((p) => ({
        stockId: p.id,
        role: p.role!,
        faces: [
          faceLayout(
            "face-width",
            [edgeMm, boardMm],
            centers.map((c) =>
              rect(c - biscuit.lengthMm / 2, (boardMm - biscuit.thicknessMm) / 2, biscuit.lengthMm, biscuit.thicknessMm, {
                depthMm: biscuit.depthMm,
                label: "biscuit slot",
              }),
            ),
            [dim("biscuit", biscuit.lengthMm), dim("count", centers.length)],
          ),
        ],
      })),
      notes: [`Lamello ${biscuit.size}: ${centers.length} biscuits on a ${edgeMm} mm edge.`],
      sources: [SOURCE_LAMELLO],
    };
  },
);

export const extraEuropeanJoints: JointType[] = [
  europeanHalfLapJoint,
  europeanBridleJoint,
  europeanThroughDovetailJoint,
  europeanFingerJoint,
  europeanScarfJoint,
  europeanDowelJoint,
  europeanTongueGrooveJoint,
  europeanRabbetJoint,
  lamelloBiscuitJoint,
];
