/**
 * 三方仕口 (Sanpou Shikuchi) — three-way joint without fasteners.
 * Parametric ratios derived from lestrrat-3d/joints (CC BY 2.0).
 */
import { dim, faceLayout, rect } from "../marking.js";
import { SOURCE_LESTRRAT_JOINTS } from "../sources.js";
import { assignRoles, minCrossSectionMm, roundMm } from "../stock.js";
import type { AdaptJointInput, AdaptedJointLayout, JointType } from "../types.js";

export const sanpouShikuchi: JointType = {
  meta: {
    id: "jp-sanpou-shikuchi",
    family: "japanese-parametric",
    style: "japanese",
    nameEn: "Sanpou Shikuchi",
    nameJa: "三方仕口",
    category: "shikuchi",
    memberCount: 3,
    status: "implemented",
    description:
      "Three cuboids meeting with half-lap / peg geometry; wings scale from bar length.",
    sources: [SOURCE_LESTRRAT_JOINTS],
    stockRoles: ["x-bar", "y-bar", "z-bar"],
  },

  adaptToStock(input: AdaptJointInput): AdaptedJointLayout {
    const pieces = assignRoles(input.stock, this.meta.stockRoles);
    const side = roundMm(input.overrides?.sideMm ?? Math.min(...pieces.map(minCrossSectionMm)));
    const lengthHint = Math.min(...pieces.map((p) => p.lengthMm));
    const wing = roundMm(
      input.overrides?.wingMm ?? Math.max(side * 0.5, (lengthHint - side) / 2),
    );
    const pegR = roundMm(side / 4);

    return {
      jointTypeId: this.meta.id,
      family: "japanese-parametric",
      resolvedParamsMm: { sideMm: side, wingMm: wing, pegRadiusMm: pegR },
      pieces: pieces.map((p) => {
        if (p.role === "z-bar") {
          return {
            stockId: p.id,
            role: p.role,
            faces: [
              faceLayout(
                "end-a",
                [side, side],
                [
                  {
                    kind: "circle",
                    points: [[side / 2, side / 2]],
                    depthMm: side,
                    label: "center peg",
                  },
                ],
                [dim("side", side), dim("peg-radius", pegR), dim("wing", wing)],
              ),
            ],
          };
        }
        if (p.role === "x-bar") {
          return {
            stockId: p.id,
            role: p.role,
            faces: [
              faceLayout(
                "face-width",
                [side + 2 * wing, side],
                [
                  rect(wing, 0, side, side / 2, { depthMm: side / 2, label: "half-lap seat" }),
                  rect(wing + side / 2, side / 2, side / 2, side / 2, {
                    depthMm: side / 2,
                    label: "inner block",
                  }),
                ],
                [dim("side", side), dim("wing", wing), dim("half-lap-depth", side / 2)],
              ),
            ],
          };
        }
        return {
          stockId: p.id,
          role: p.role,
          faces: [
            faceLayout(
              "face-width",
              [side + 2 * wing, side],
              [
                rect(wing, side / 2, side / 2, side / 2, {
                  depthMm: side / 2,
                  label: "y-bar lap",
                }),
              ],
              [dim("side", side), dim("wing", wing)],
            ),
          ],
        };
      }),
      notes: [
        "Credit: geometry ratios from lestrrat-3d/joints (CC BY 2.0).",
        "Upstream model notes no built-in clearance — leave fit allowance when machining.",
      ],
      sources: this.meta.sources,
    };
  },
};
