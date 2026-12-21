import type { SourceCitation } from "./types.js";

export const SOURCE_LESTRRAT_JOINTS: SourceCitation = {
  kind: "openscad-repo",
  title: "lestrrat-3d/joints — Traditional Japanese Carpentry Joints (OpenSCAD)",
  author: "lestrrat",
  url: "https://github.com/lestrrat-3d/joints",
  license: "CC BY 2.0",
  note: "Vendored under woodstruct/third_party/lestrrat-joints for attribution/reference",
};

export const SOURCE_SEIKE: SourceCitation = {
  kind: "book",
  title: "The Art of Japanese Joinery",
  author: "Kiyosi Seike",
  note: "Shambhala/Weatherhill editions (e.g. ISBN 9781645473862). Classical proportions and joint vocabulary; encode as parameters only. Buy list: docs/plans/japanese-korean-joinery-cnc-sources.md",
};

export const SOURCE_BRACHT: SourceCitation = {
  kind: "book",
  title: "Japanese Joinery",
  author: "Dorian Bracht",
  note: "GMC 2024 (ISBN 9781784945565). MiGumi dataset source catalog. Buy list: docs/plans/japanese-korean-joinery-cnc-sources.md",
};

export const SOURCE_CLASSICAL_ARCHITECTURE: SourceCitation = {
  kind: "book",
  title: "Wood Joints in Classical Japanese Architecture",
  author: "Torashichi Sumiyoshi; Gengo Matsui",
  note: "1991 English of Mokuzō no tsugite to shiguchi. Encode ratios only (SPLICE 01–04, connecting joints). Local PDF under references/books/ is for the author desk — never commit plates into the catalog.",
};

export const SOURCE_KOREAN_GYEOLGU: SourceCitation = {
  kind: "book",
  title: "한국 전통 목조건축의 결구법: 맞춤과 이음",
  author: "정연상",
  note: "ISBN 9788987936260. Primary Korean taxonomy. Buy list: docs/plans/japanese-korean-joinery-cnc-sources.md",
};

export const SOURCE_KOREAN_HANOK_SILMU: SourceCitation = {
  kind: "book",
  title: "비율로 보는 한옥실무",
  author: "서정원",
  note: "개정판 ISBN 9791157786350. Proportions and 치목 order for adaptToStock",
};

export const SOURCE_COMPLETE_GUIDE: SourceCitation = {
  kind: "book",
  title: "The Complete Japanese Joinery",
  author: "Hideo Sato; Yasuo Nakahara",
  note: "Hartley & Marks English edition (ISBN 9780881791211). Cutting sequences on rectangular stock; ratios go into references/joints/*.md only — no plate images in the repo.",
};

export const BOOK_SOURCES: SourceCitation[] = [
  SOURCE_SEIKE,
  SOURCE_BRACHT,
  SOURCE_CLASSICAL_ARCHITECTURE,
  SOURCE_COMPLETE_GUIDE,
];

export const KOREAN_BOOK_SOURCES: SourceCitation[] = [
  SOURCE_KOREAN_GYEOLGU,
  SOURCE_KOREAN_HANOK_SILMU,
];
