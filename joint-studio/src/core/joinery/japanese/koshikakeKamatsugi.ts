/**
 * 腰掛け鎌継ぎ — Sumiyoshi SPLICE 02 gooseneck (scaled from 105 mm sample).
 * Ratios: woodstruct/references/joints/jp-koshikake-kamatsugi.md. No plate copy.
 */
import { buildJointTypeFromSource, parseJointSourceMarkdown } from "../jointSource.js";
import type { JointType } from "../types.js";

const SOURCE_MARKDOWN = `# jp-koshikake-kamatsugi

- tradition: japanese
- author: Torashichi Sumiyoshi; Gengo Matsui
- title: Wood Joints in Classical Japanese Architecture
- pages: 5-7 (SPLICE 02)
- minThicknessMm: 105
- maxThicknessMm: 200
- minLengthMm: 400

## Ratios

- tongueLength = thickness * 150 / 105
- neckWidth = thickness * 30 / 105
- headWidth = thickness * 46 / 105
- seatDepth = thickness / 2
- halfDepth = thickness / 2
- tip = thickness * 15 / 105
- midSegment = thickness * 75 / 105
- flareLength = thickness * 60 / 105
- spliceLength = thickness * 150 / 105
- gooseneckRise = thickness * 15 / 105
- leeway = max(0.1, thickness * 0.02)

## Stock roles

- male
- female
`;

const note = parseJointSourceMarkdown("jp-koshikake-kamatsugi", SOURCE_MARKDOWN);
if (!note) throw new Error("jp-koshikake-kamatsugi source note failed to parse");

export const koshikakeKamatsugi: JointType = (() => {
  const type = buildJointTypeFromSource(note);
  type.meta = {
    ...type.meta,
    style: "japanese",
    nameEn: "Koshikake Kamatsugi",
    nameJa: "腰掛け鎌継ぎ",
    description:
      "Gooseneck scarf (Sumiyoshi SPLICE 02): at 105 mm, tongue 150, neck 30, head 46, half-depth seat — scales with timber.",
  };
  return type;
})();
