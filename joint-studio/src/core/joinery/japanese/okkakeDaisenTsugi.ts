/**
 * 追掛大栓継ぎ — Sumiyoshi SPLICE 03 (1:20 scarf, two draw pins).
 * Ratios: woodstruct/references/joints/jp-okkake-daisen-tsugi.md. No plate copy.
 */
import { buildJointTypeFromSource, parseJointSourceMarkdown } from "../jointSource.js";
import type { JointType } from "../types.js";

const SOURCE_MARKDOWN = `# jp-okkake-daisen-tsugi

- tradition: japanese
- author: Torashichi Sumiyoshi; Gengo Matsui
- title: Wood Joints in Classical Japanese Architecture
- pages: 8-10 (SPLICE 03)
- minThicknessMm: 105
- maxThicknessMm: 120
- minLengthMm: 400

## Ratios

- spliceLength = thickness * 356 / 105
- quarter = thickness * 89 / 105
- rabbet = thickness * 15 / 105
- drawPinDiameter = thickness * 15 / 105
- halfDepth = thickness / 2
- slopeRise = thickness * 17.8 / 105
- midStep = thickness * 37.5 / 105
- neckWidth = thickness * 30 / 105
- leeway = max(0.1, thickness * 0.02)

## Stock roles

- male
- female
`;

const note = parseJointSourceMarkdown("jp-okkake-daisen-tsugi", SOURCE_MARKDOWN);
if (!note) throw new Error("jp-okkake-daisen-tsugi source note failed to parse");

export const okkakeDaisenTsugi: JointType = (() => {
  const type = buildJointTypeFromSource(note);
  type.meta = {
    ...type.meta,
    style: "japanese",
    nameEn: "Okkake Daisen Tsugi",
    nameJa: "追掛大栓継ぎ",
    category: "tsugite",
    description:
      "Rabbeted oblique scarf (Sumiyoshi SPLICE 03): at 105 mm, splice 356 (4×89), rabbet/pin 15, 1:20 slope, two draw pins.",
  };
  return type;
})();
