/**
 * 蟻掛け / stepped dovetail (Koshikake aritsugi) — Sumiyoshi SPLICE 01.
 * Ratios: woodstruct/references/joints/jp-ari-kake.md (pages 2–3). No plate copy.
 */
import { buildJointTypeFromSource, parseJointSourceMarkdown } from "../jointSource.js";
import type { JointType } from "../types.js";

const SOURCE_MARKDOWN = `# jp-ari-kake

- tradition: japanese
- author: Torashichi Sumiyoshi; Gengo Matsui
- title: Wood Joints in Classical Japanese Architecture
- pages: 2-3 (SPLICE 01 Koshikake aritsugi)
- minThicknessMm: 105
- maxThicknessMm: 120
- minLengthMm: 400

## Ratios

Half-lap seat plus tip ari (vertical drop-in). At 105 mm: overlap 75 = flat lap 60 + tip ari 15; neck 30 → tail 50.

- overlap = thickness * 75 / 105
- stepLength = thickness * 60 / 105
- dovetailLength = thickness * 15 / 105
- neckWidth = thickness * 30 / 105
- tailWidth = thickness * 50 / 105
- halfDepth = thickness / 2
- lip = thickness * 15 / 105
- flareRun = thickness * 10 / 105
- leeway = max(0.1, thickness * 0.02)

## Stock roles

- male
- female
`;

const note = parseJointSourceMarkdown("jp-ari-kake", SOURCE_MARKDOWN);
if (!note) throw new Error("jp-ari-kake source note failed to parse");

export const ariKake: JointType = (() => {
  const type = buildJointTypeFromSource(note);
  type.meta = {
    ...type.meta,
    style: "japanese",
    nameEn: "Ari Kake",
    nameJa: "蟻掛け",
    category: "shikuchi",
      description:
      "Stepped dovetail splice (Sumiyoshi SPLICE 01): half-lap seat 60 + tip ari 15 (neck 30 → tail 50); male drops in vertically.",
  };
  return type;
})();
