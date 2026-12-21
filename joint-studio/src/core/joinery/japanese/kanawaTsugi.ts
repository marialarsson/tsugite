/**
 * 金輪継ぎ — Sumiyoshi SPLICE 04 (axial shift + one centre pin).
 * Ratios: woodstruct/references/joints/jp-kanawa-tsugi.md. No plate copy.
 */
import { buildJointTypeFromSource, parseJointSourceMarkdown } from "../jointSource.js";
import type { JointType } from "../types.js";

const SOURCE_MARKDOWN = `# jp-kanawa-tsugi

- tradition: japanese
- author: Torashichi Sumiyoshi; Gengo Matsui
- title: Wood Joints in Classical Japanese Architecture
- pages: 11-13 (SPLICE 04)
- minThicknessMm: 105
- maxThicknessMm: 120
- minLengthMm: 400

## Ratios

- spliceLength = thickness * 356 / 105
- halfSplice = thickness * 178 / 105
- rabbet = thickness * 15 / 105
- drawPinDiameter = thickness * 15 / 105
- halfDepth = thickness / 2
- slopeRise = thickness * 17.8 / 105
- axialGap = thickness * 20 / 105
- neckWidth = thickness * 30 / 105
- leeway = max(0.1, thickness * 0.02)

## Stock roles

- male
- female
`;

const note = parseJointSourceMarkdown("jp-kanawa-tsugi", SOURCE_MARKDOWN);
if (!note) throw new Error("jp-kanawa-tsugi source note failed to parse");

export const kanawaTsugi: JointType = (() => {
  const type = buildJointTypeFromSource(note);
  type.meta = {
    ...type.meta,
    style: "japanese",
    nameEn: "Kanawa Tsugi",
    nameJa: "金輪継ぎ",
    category: "tsugite",
    description:
      "Mortised rabbeted oblique splice (Sumiyoshi SPLICE 04): at 105 mm, splice 356, axial shift, one centre draw pin.",
  };
  return type;
})();