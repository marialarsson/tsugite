/**
 * 井桁仕口 (Igeta Shikuchi) — three mutually perpendicular bars.
 * Parametric ratios derived from lestrrat-3d/joints (CC BY 2.0).
 */
import { dim, faceLayout, rect } from "../marking.js";
import { SOURCE_LESTRRAT_JOINTS } from "../sources.js";
import { assignRoles, defaultLeewayMm, minCrossSectionMm, roundMm } from "../stock.js";
import type { AdaptJointInput, AdaptedJointLayout, JointType } from "../types.js";

export const igetaShikuchi: JointType = {
  meta: {
    id: "jp-igeta-shikuchi",
    family: "japanese-parametric",
    style: "japanese",
    nameEn: "Igeta Shikuchi",
    nameJa: "井桁仕口",
    category: "shikuchi",
    memberCount: 3,
    status: "implemented",
    description:
      "Well-curb style three-way perpendicular joint; finger tenons at size/3 of the governing square.",
    sources: [SOURCE_LESTRRAT_JOINTS],
    stockRoles: ["x-bar", "y-bar", "z-bar"],
  },

  adaptToStock(input: AdaptJointInput): AdaptedJointLayout {
    const pieces = assignRoles(input.stock, this.meta.stockRoles);
    const governing = Math.min(...pieces.map(minCrossSectionMm));
    const size = roundMm(input.overrides?.sizeMm ?? governing);
    const leeway = roundMm(input.overrides?.leewayMm ?? defaultLeewayMm(size, 0.03));
    const finger = roundMm(size / 3);
    const half = roundMm(size / 2);

    return {
      jointTypeId: this.meta.id,
      family: "japanese-parametric",
      resolvedParamsMm: { sizeMm: size, leewayMm: leeway, fingerMm: finger, halfMm: half },
      pieces: pieces.map((p) => {
        if (p.role === "z-bar") {
          return {
            stockId: p.id,
            role: p.role,
            faces: [
              faceLayout(
                "end-a",
                [size, size],
                [
                  rect(0, 0, finger, finger, { depthMm: size, label: "finger" }),
                  rect(size - finger, 0, finger, finger, { depthMm: size, label: "finger" }),
                  rect(0, size - finger, finger, finger, { depthMm: size, label: "finger" }),
                  rect(size - finger, size - finger, finger, finger, {
                    depthMm: size,
                    label: "finger",
                  }),
                ],
                [dim("size", size), dim("finger", finger), dim("leeway", leeway)],
              ),
            ],
          };
        }
        // x/y bars: lap + central tongue of height half / finger width
        return {
          stockId: p.id,
          role: p.role,
          faces: [
            faceLayout(
              "end-a",
              [size, size],
              [
                rect(finger, 0, finger, half, { depthMm: size, label: "lower tongue" }),
                rect(finger, half, finger, half, { depthMm: finger, label: "upper tongue a" }),
                rect(size - finger, half, finger, half, {
                  depthMm: finger,
                  label: "upper tongue b",
                }),
              ],
              [dim("size", size), dim("finger", finger), dim("half", half)],
            ),
            faceLayout(
              "face-width",
              [p.lengthMm, size],
              [rect(0, finger, size, finger, { label: "joint zone along length" })],
              [dim("joint-zone-length", size)],
            ),
          ],
        };
      }),
      notes: [
        "Credit: geometry ratios from lestrrat-3d/joints (CC BY 2.0).",
        "Square the three bars to the governing min(width, thickness) unless sizeMm override is set.",
        "Apply leeway on mating faces when cutting from wood.",
      ],
      sources: this.meta.sources,
    };
  },
};
