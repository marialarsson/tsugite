/**
 * 蟻ほぞ差し仕口 (Ari Hozo Sashi Shikuchi) — dovetailed tenon into a through member.
 * Parametric ratios derived from lestrrat-3d/joints (CC BY 2.0).
 */
import { dim, faceLayout, rect } from "../marking.js";
import { SOURCE_LESTRRAT_JOINTS } from "../sources.js";
import { assignRoles, defaultLeewayMm, minCrossSectionMm, roundMm } from "../stock.js";
import type { AdaptJointInput, AdaptedJointLayout, JointType } from "../types.js";

/** Upstream uses absolute mm at size=15; scale those constants with size. */
const REF_SIZE = 15;
const REF_ARI_TOP_WIDTH = 11;

export const ariHozoSashi: JointType = {
  meta: {
    id: "jp-ari-hozo-sashi",
    family: "japanese-parametric",
    style: "japanese",
    nameEn: "Ari Hozo Sashi Shikuchi",
    nameJa: "蟻ほぞ差し仕口",
    category: "shikuchi",
    memberCount: 2,
    status: "implemented",
    description:
      "Double dovetail (ari) tenon entering a perpendicular female bar; angles from reference model.",
    sources: [SOURCE_LESTRRAT_JOINTS],
    stockRoles: ["male", "female"],
  },

  adaptToStock(input: AdaptJointInput): AdaptedJointLayout {
    const pieces = assignRoles(input.stock, this.meta.stockRoles);
    const size = roundMm(input.overrides?.sizeMm ?? Math.min(...pieces.map(minCrossSectionMm)));
    const leeway = roundMm(input.overrides?.leewayMm ?? defaultLeewayMm(size, 0.02));
    const scale = size / REF_SIZE;
    const ariTopWidth = roundMm(input.overrides?.ariTopWidthMm ?? REF_ARI_TOP_WIDTH * scale);
    const topDepth = roundMm(size / 3);
    const bottomDepth = roundMm(size / 5);
    const ariTopSlantDeg = input.overrides?.ariTopSlantDeg ?? 7;
    const ariBottomVerticalSlantDeg = input.overrides?.ariBottomVerticalSlantDeg ?? 10;

    return {
      jointTypeId: this.meta.id,
      family: "japanese-parametric",
      resolvedParamsMm: {
        sizeMm: size,
        leewayMm: leeway,
        ariTopWidthMm: ariTopWidth,
        topAriDepthMm: topDepth,
        bottomAriDepthMm: bottomDepth,
        ariTopSlantDeg,
        ariBottomVerticalSlantDeg,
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
                  rect(0, (size * 2) / 3, size, topDepth, {
                    label: "top ari zone",
                  }),
                  rect(0, size / 3, size, bottomDepth, {
                    label: "bottom ari zone",
                  }),
                ],
                [
                  dim("size", size),
                  dim("ari-top-width", ariTopWidth),
                  dim("top-ari-depth", topDepth),
                  dim("bottom-ari-depth", bottomDepth),
                ],
              ),
              faceLayout(
                "face-width",
                [size * 2, size],
                [rect(size, 0, size, size, { label: "tenon projection (~1×size)" })],
                [dim("tenon-length", size)],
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
              [p.lengthMm, size],
              [
                rect(p.lengthMm / 2 - size / 2, (size * 2) / 3, size, topDepth, {
                  depthMm: size,
                  label: "top ari mortise",
                }),
                rect(p.lengthMm / 2 - size / 2, size / 3, size, bottomDepth, {
                  depthMm: size,
                  label: "bottom ari mortise",
                }),
              ],
              [dim("mortise-span", size), dim("leeway", leeway)],
            ),
          ],
        };
      }),
      notes: [
        "Credit: geometry ratios from lestrrat-3d/joints (CC BY 2.0).",
        `Dovetail top width scales from ${REF_ARI_TOP_WIDTH}mm @ ${REF_SIZE}mm reference size.`,
        `Top slant ${ariTopSlantDeg}°, bottom vertical slant ${ariBottomVerticalSlantDeg}° (from OpenSCAD).`,
      ],
      sources: this.meta.sources,
    };
  },
};
