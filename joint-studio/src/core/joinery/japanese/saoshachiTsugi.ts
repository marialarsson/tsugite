/**
 * 竿車知継ぎ (Saoshachi Tsugi) — keyed scarf splice with stoppers.
 * Parametric ratios derived from lestrrat-3d/joints (CC BY 2.0).
 */
import { dim, faceLayout, rect } from "../marking.js";
import { SOURCE_LESTRRAT_JOINTS } from "../sources.js";
import { assignRoles, minCrossSectionMm, roundMm } from "../stock.js";
import type { AdaptJointInput, AdaptedJointLayout, JointType } from "../types.js";

export const saoshachiTsugi: JointType = {
  meta: {
    id: "jp-saoshachi-tsugi",
    family: "japanese-parametric",
    style: "japanese",
    nameEn: "Saoshachi Tsugi",
    nameJa: "竿車知継ぎ",
    category: "tsugite",
    memberCount: 2,
    status: "implemented",
    description:
      "End-to-end scarf with male tongue, female socket, and angled stopper keys.",
    sources: [SOURCE_LESTRRAT_JOINTS],
    stockRoles: ["male", "female"],
  },

  adaptToStock(input: AdaptJointInput): AdaptedJointLayout {
    const pieces = assignRoles(input.stock, this.meta.stockRoles);
    const size = roundMm(input.overrides?.sizeMm ?? Math.min(...pieces.map(minCrossSectionMm)));
    // Lestrrat models the splice on a bar four sections long, so the shoulders meet.
    const height = roundMm(input.overrides?.heightMm ?? size * 4);
    const leeway = roundMm(input.overrides?.leewayMm ?? Math.max(0.1, size * 0.025));
    const tongueW = roundMm(size / 5);
    const tongueH = roundMm((size * 2) / 3);
    const tongueZ = roundMm(size / 3);
    const maleLen = roundMm(height / 4);
    const overlap = roundMm(height / 2);

    return {
      jointTypeId: this.meta.id,
      family: "japanese-parametric",
      resolvedParamsMm: {
        sizeMm: size,
        heightMm: height,
        leewayMm: leeway,
        tongueWidthMm: tongueW,
        tongueHeightMm: tongueH,
        tongueRiseMm: tongueZ,
        maleLengthMm: maleLen,
        overlapMm: overlap,
      },
      pieces: pieces.map((p) => {
        if (p.role === "male") {
          return {
            stockId: p.id,
            role: p.role,
            faces: [
              faceLayout(
                "end-a",
                [size, size],
                [
                  rect((size * 2) / 5, tongueZ, tongueW, tongueH, {
                    label: "male tongue section",
                  }),
                ],
                [dim("size", size), dim("tongue-width", tongueW), dim("tongue-height", tongueH)],
              ),
              faceLayout(
                "face-width",
                [height, size],
                [
                  rect(maleLen, tongueZ, overlap, tongueH, {
                    label: "tongue along length",
                  }),
                  rect(size / 5, size - size / 10, tongueW, size / 10, {
                    depthMm: tongueH,
                    label: "key seat a",
                  }),
                  rect((size * 3) / 5, size - size / 10, tongueW, size / 10, {
                    depthMm: tongueH,
                    label: "key seat b",
                  }),
                ],
                [dim("male-body", maleLen), dim("overlap", overlap), dim("leeway", leeway)],
              ),
            ],
          };
        }
        return {
          stockId: p.id,
          role: p.role,
          faces: [
            faceLayout(
              "end-a",
              [size, size],
              [
                rect((size * 2) / 5 - leeway, tongueZ, tongueW + leeway, tongueH, {
                  depthMm: overlap + leeway,
                  label: "female socket",
                }),
              ],
              [dim("socket-width", tongueW + leeway), dim("socket-height", tongueH)],
            ),
            faceLayout(
              "face-width",
              [height, size],
              [
                rect(0, tongueZ, overlap + leeway, tongueH, {
                  depthMm: size,
                  label: "socket pocket",
                }),
              ],
              [dim("overlap", overlap), dim("leeway", leeway)],
            ),
          ],
        };
      }),
      notes: [
        "Credit: geometry ratios from lestrrat-3d/joints (CC BY 2.0).",
        "Stopper keys (車知) are separate small pieces — size ~ tongue width × thickness.",
        "Angled key slots follow atan((1+leeway)/(size/5+leeway)) from the OpenSCAD model.",
      ],
      sources: this.meta.sources,
    };
  },
};
