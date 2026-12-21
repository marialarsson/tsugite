import type { SourceCitation } from "../types.js";
import { EUROPEAN_MT_NOTE, EUROPEAN_SHOULDER_NOTE } from "../../structure/european.js";

/** Public-domain English carpentry manual — ratios only, never plate images. */
export const SOURCE_GUTENBERG_WOODWORK: SourceCitation = {
  kind: "book",
  title: "Woodwork Joints",
  author: "William Fairham",
  url: "https://www.gutenberg.org/ebooks/21531",
  license: "Public domain (Project Gutenberg #21531)",
  note: "Halved, bridle, scarf, dovetail, tongue-and-groove vocabulary. Encode millimetre ratios only; do not copy figures.",
};

export const SOURCE_SHOP_MT: SourceCitation = {
  kind: "internal",
  title: EUROPEAN_MT_NOTE,
  note: "Shop rule (epic 17 / 62), not a scanned plate.",
};

export const SOURCE_SHOP_SHOULDER: SourceCitation = {
  kind: "internal",
  title: EUROPEAN_SHOULDER_NOTE,
  note: "Shop rule (epic 62), not a scanned plate.",
};

export const SOURCE_SHOP_DOWEL: SourceCitation = {
  kind: "internal",
  title: "European dowels: Ø8 mm. 30 mm from each edge when the face allows, otherwise the inset and the count that still fit, at least 32 mm apart and no more than 120 mm.",
  note: "Shop rule for a dowel joint; glue rate follows the kitchen solver.",
};

export const SOURCE_LAMELLO: SourceCitation = {
  kind: "internal",
  title: "Lamello original wood biscuits 0, 10, and 20. Cutting depths 8, 10, and 12.3 mm.",
  note: "Published Lamello sizes already used by the sheet solver. A biscuit joint is this joint.",
};
