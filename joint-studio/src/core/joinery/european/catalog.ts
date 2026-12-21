/**
 * European shop-rule joints for the style gallery and structure solver.
 * Mortise/tenon and shoulder match epic 17 / 62; further types from Fairham (PD) + epic 17 dowels.
 */

import { EUROPEAN_MT_NOTE, EUROPEAN_SHOULDER_NOTE } from "../../structure/european.js";
import { dim, faceLayout, rect } from "../marking.js";
import { assignRoles, minCrossSectionMm, roundMm } from "../stock.js";
import { getJointType, registerJointType } from "../registry.js";
import type { AdaptJointInput, AdaptedJointLayout, JointType } from "../types.js";
import { extraEuropeanJoints } from "./shopJoints.js";
import { SOURCE_SHOP_MT, SOURCE_SHOP_SHOULDER } from "./sources.js";

export const europeanMortiseTenonJoint: JointType = {
  meta: {
    id: "european-mortise-tenon",
    family: "european-shop",
    style: "european",
    nameEn: "Mortise and tenon",
    nameJa: "ほぞ差し",
    category: "mortise",
    memberCount: 2,
    status: "implemented",
    description:
      "European mortise and tenon: tenon thickness = member thickness / 3; tenon length = receiving width × 2/3. Shop rule.",
    sources: [SOURCE_SHOP_MT],
    stockRoles: ["male", "female"],
  },

  adaptToStock(input: AdaptJointInput): AdaptedJointLayout {
    const pieces = assignRoles(input.stock, this.meta.stockRoles);
    const male = pieces.find((p) => p.role === "male")!;
    const female = pieces.find((p) => p.role === "female")!;
    const thicknessMm = roundMm(male.thicknessMm / 3);
    const lengthMm = roundMm((female.widthMm * 2) / 3);
    const widthMm = roundMm(male.widthMm);
    const memberThicknessMm = roundMm(male.thicknessMm);
    const memberWidthMm = roundMm(male.widthMm);
    const size = roundMm(Math.min(...pieces.map(minCrossSectionMm)));
    return {
      jointTypeId: this.meta.id,
      family: "european-shop",
      resolvedParamsMm: {
        thicknessMm,
        lengthMm,
        widthMm,
        memberThicknessMm,
        memberWidthMm,
        receivingWidthMm: roundMm(female.widthMm),
      },
      pieces: [
        {
          stockId: male.id,
          role: "male",
          faces: [
            faceLayout(
              "end-a",
              [widthMm, male.thicknessMm],
              [
                rect((widthMm - thicknessMm) / 2, 0, thicknessMm, male.thicknessMm, {
                  depthMm: lengthMm,
                  label: "tenon",
                }),
              ],
              [dim("tenon thickness", thicknessMm), dim("tenon length", lengthMm)],
            ),
          ],
        },
        {
          stockId: female.id,
          role: "female",
          faces: [
            faceLayout(
              "face-width",
              [female.lengthMm, female.thicknessMm],
              [
                rect(0, (female.thicknessMm - thicknessMm) / 2, lengthMm, thicknessMm, {
                  depthMm: widthMm,
                  label: "mortise",
                }),
              ],
              [dim("mortise width", thicknessMm), dim("mortise depth", lengthMm)],
            ),
          ],
        },
      ],
      notes: [EUROPEAN_MT_NOTE, `Governing section ${size} mm.`],
      sources: [SOURCE_SHOP_MT],
    };
  },
};

export const europeanShoulderJoint: JointType = {
  meta: {
    id: "european-shoulder",
    family: "european-shop",
    style: "european",
    nameEn: "Shoulder housing",
    nameJa: "肩掛け",
    category: "shoulder",
    memberCount: 2,
    status: "implemented",
    description:
      "European shoulder: arriving end cut at the drawn angle; receiver housed one third of its thickness. Shop rule.",
    sources: [SOURCE_SHOP_SHOULDER],
    stockRoles: ["male", "female"],
  },

  adaptToStock(input: AdaptJointInput): AdaptedJointLayout {
    const pieces = assignRoles(input.stock, this.meta.stockRoles);
    const male = pieces.find((p) => p.role === "male")!;
    const female = pieces.find((p) => p.role === "female")!;
    const housingMm = roundMm(female.thicknessMm / 3);
    const angleDeg = roundMm(input.overrides?.angleDeg ?? 45);
    return {
      jointTypeId: this.meta.id,
      family: "european-shop",
      resolvedParamsMm: { housingMm, angleDeg, widthMm: roundMm(male.widthMm) },
      pieces: [
        {
          stockId: male.id,
          role: "male",
          faces: [
            faceLayout(
              "end-a",
              [male.widthMm, male.thicknessMm],
              [
                rect(0, 0, male.widthMm, male.thicknessMm, {
                  depthMm: housingMm,
                  label: "shoulder cut",
                }),
              ],
              [dim("housing", housingMm), dim("angle", angleDeg)],
            ),
          ],
        },
        {
          stockId: female.id,
          role: "female",
          faces: [
            faceLayout(
              "face-width",
              [female.lengthMm, female.thicknessMm],
              [
                rect(0, 0, male.widthMm, housingMm, {
                  depthMm: male.widthMm,
                  label: "housing",
                }),
              ],
              [dim("housing depth", housingMm)],
            ),
          ],
        },
      ],
      notes: [EUROPEAN_SHOULDER_NOTE],
      sources: [SOURCE_SHOP_SHOULDER],
    };
  },
};

export const implementedEuropeanJoints: JointType[] = [
  europeanMortiseTenonJoint,
  europeanShoulderJoint,
  ...extraEuropeanJoints,
];

let seeded = false;

export function ensureEuropeanJoineryRegistered(): void {
  if (seeded) return;
  for (const joint of implementedEuropeanJoints) {
    if (!getJointType(joint.meta.id)) registerJointType(joint);
  }
  seeded = true;
}

export function resetEuropeanJoinerySeedFlag(): void {
  seeded = false;
}
