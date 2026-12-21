/**
 * Offline studio stills for the joinery style gallery.
 * Wood-tone filled isometrics we own — not book plates, not network photos.
 */

export interface JoinerySchematic {
  viewBox: string;
  /** Outline / edge strokes. */
  paths: string[];
  /** Filled wood faces (studio still). */
  fills?: Array<{ d: string; tone: "light" | "mid" | "dark" }>;
}

const FALLBACK: JoinerySchematic = {
  viewBox: "0 0 40 40",
  paths: ["M 8 20 L 32 20", "M 20 8 L 20 32"],
  fills: [{ d: "M 12 12 L 28 12 L 28 28 L 12 28 Z", tone: "mid" }],
};

/** Distinct wood-tone still per known joint id. */
const BY_ID: Record<string, JoinerySchematic> = {
  "european-mortise-tenon": {
    viewBox: "0 0 48 36",
    fills: [
      { d: "M 4 10 L 22 10 L 22 26 L 4 26 Z", tone: "mid" },
      { d: "M 22 14 L 34 14 L 34 22 L 22 22 Z", tone: "light" },
      { d: "M 34 10 L 44 10 L 44 26 L 34 26 Z", tone: "dark" },
    ],
    paths: [
      "M 4 10 L 22 10 L 22 26 L 4 26 Z",
      "M 22 14 L 34 14 L 34 22 L 22 22",
      "M 34 10 L 44 10 L 44 26 L 34 26",
    ],
  },
  "european-shoulder": {
    viewBox: "0 0 48 36",
    fills: [
      { d: "M 6 8 L 28 8 L 28 18 L 18 28 L 6 28 Z", tone: "mid" },
      { d: "M 28 12 L 42 12 L 42 28 L 28 28 Z", tone: "dark" },
    ],
    paths: ["M 6 8 L 28 8 L 28 18 L 18 28 L 6 28 Z", "M 28 12 L 42 12 L 42 28 L 28 28", "M 18 18 L 28 18"],
  },
  "european-half-lap": {
    viewBox: "0 0 48 36",
    fills: [
      { d: "M 4 8 L 28 8 L 28 18 L 4 18 Z", tone: "mid" },
      { d: "M 20 18 L 44 18 L 44 28 L 20 28 Z", tone: "dark" },
      { d: "M 20 8 L 28 8 L 28 18 L 20 18 Z", tone: "light" },
    ],
    paths: ["M 4 8 L 28 8 L 28 18 L 4 18 Z", "M 20 18 L 44 18 L 44 28 L 20 28 Z"],
  },
  "european-bridle": {
    viewBox: "0 0 48 36",
    fills: [
      { d: "M 6 8 L 18 8 L 18 28 L 6 28 Z", tone: "dark" },
      { d: "M 18 12 L 30 12 L 30 24 L 18 24 Z", tone: "light" },
      { d: "M 30 8 L 42 8 L 42 28 L 30 28 Z", tone: "mid" },
    ],
    paths: ["M 6 8 L 18 8 L 18 28 L 6 28 Z", "M 18 12 L 30 12 L 30 24 L 18 24", "M 30 8 L 42 8 L 42 28 L 30 28"],
  },
  "european-through-dovetail": {
    viewBox: "0 0 48 36",
    fills: [
      { d: "M 4 8 L 18 8 L 22 18 L 18 28 L 4 28 Z", tone: "mid" },
      { d: "M 18 8 L 44 8 L 44 28 L 18 28 L 22 18 Z", tone: "dark" },
    ],
    paths: ["M 4 8 L 18 8 L 22 18 L 18 28 L 4 28 Z", "M 18 8 L 44 8 L 44 28 L 18 28"],
  },
  "european-finger": {
    viewBox: "0 0 48 36",
    fills: [
      { d: "M 4 8 L 16 8 L 16 14 L 4 14 Z", tone: "mid" },
      { d: "M 4 20 L 16 20 L 16 28 L 4 28 Z", tone: "mid" },
      { d: "M 16 14 L 28 14 L 28 20 L 16 20 Z", tone: "light" },
      { d: "M 28 8 L 44 8 L 44 28 L 28 28 Z", tone: "dark" },
    ],
    paths: ["M 4 8 L 16 8 L 16 28 L 4 28", "M 16 8 L 28 8 L 28 28 L 16 28", "M 28 8 L 44 8 L 44 28 L 28 28"],
  },
  "european-scarf": {
    viewBox: "0 0 52 28",
    fills: [
      { d: "M 4 8 L 28 8 L 20 20 L 4 20 Z", tone: "mid" },
      { d: "M 28 8 L 48 8 L 48 20 L 20 20 Z", tone: "dark" },
    ],
    paths: ["M 4 8 L 28 8 L 20 20 L 4 20 Z", "M 28 8 L 48 8 L 48 20 L 20 20"],
  },
  "lamello-biscuit": {
    viewBox: "0 0 48 36",
    fills: [
      { d: "M 4 10 L 22 10 L 22 26 L 4 26 Z", tone: "mid" },
      { d: "M 26 10 L 44 10 L 44 26 L 26 26 Z", tone: "dark" },
    ],
    paths: [
      "M 4 10 L 22 10 L 22 26 L 4 26 Z",
      "M 26 10 L 44 10 L 44 26 L 26 26 Z",
      "M 16 16 A 6 3 0 1 1 16 22 A 6 3 0 1 1 16 16",
      "M 32 16 A 6 3 0 1 1 32 22 A 6 3 0 1 1 32 16",
    ],
  },
  "european-dowel": {
    viewBox: "0 0 48 36",
    fills: [
      { d: "M 4 10 L 22 10 L 22 26 L 4 26 Z", tone: "mid" },
      { d: "M 26 10 L 44 10 L 44 26 L 26 26 Z", tone: "dark" },
    ],
    paths: [
      "M 4 10 L 22 10 L 22 26 L 4 26 Z",
      "M 26 10 L 44 10 L 44 26 L 26 26 Z",
      "M 18 14 A 3 3 0 1 1 18 20 A 3 3 0 1 1 18 14",
      "M 30 14 A 3 3 0 1 1 30 20 A 3 3 0 1 1 30 14",
    ],
  },
  "european-tongue-groove": {
    viewBox: "0 0 48 36",
    fills: [
      { d: "M 4 10 L 20 10 L 20 26 L 4 26 Z", tone: "mid" },
      { d: "M 20 14 L 28 14 L 28 22 L 20 22 Z", tone: "light" },
      { d: "M 28 10 L 44 10 L 44 26 L 28 26 Z", tone: "dark" },
    ],
    paths: ["M 4 10 L 20 10 L 20 26 L 4 26 Z", "M 20 14 L 28 14 L 28 22 L 20 22", "M 28 10 L 44 10 L 44 26 L 28 26"],
  },
  "european-rabbet": {
    viewBox: "0 0 48 36",
    fills: [
      { d: "M 4 10 L 24 10 L 24 18 L 16 18 L 16 26 L 4 26 Z", tone: "mid" },
      { d: "M 24 10 L 44 10 L 44 26 L 16 26 L 16 18 L 24 18 Z", tone: "dark" },
    ],
    paths: ["M 4 10 L 24 10 L 24 18 L 16 18 L 16 26 L 4 26 Z", "M 24 10 L 44 10 L 44 26 L 16 26"],
  },
  "tsugite-voxel": {
    viewBox: "0 0 40 40",
    fills: [
      { d: "M 6 10 L 18 10 L 18 18 L 10 18 L 10 30 L 22 30 L 22 22 L 6 22 Z", tone: "mid" },
      { d: "M 18 10 L 34 10 L 34 22 L 22 22 L 22 18 L 18 18 Z", tone: "dark" },
    ],
    paths: [
      "M 6 10 L 18 10 L 18 18 L 10 18 L 10 30 L 22 30 L 22 22 L 30 22 L 30 34 L 6 34 Z",
      "M 18 10 L 34 10 L 34 22 L 22 22 L 22 18 L 18 18",
    ],
  },
  /** Igeta: well-crib crossing with half-laps on both bars (Seike / lestrrat). */
  "jp-igeta-shikuchi": {
    viewBox: "0 0 48 48",
    fills: [
      { d: "M 4 20 L 20 20 L 20 24 L 28 24 L 28 28 L 20 28 L 20 32 L 4 32 Z", tone: "mid" },
      { d: "M 20 4 L 28 4 L 28 20 L 24 20 L 24 28 L 28 28 L 28 44 L 20 44 Z", tone: "dark" },
      { d: "M 20 20 L 28 20 L 28 28 L 20 28 Z", tone: "light" },
    ],
    paths: [
      "M 4 20 L 44 20 L 44 28 L 28 28 L 28 44 L 20 44 L 20 28 L 4 28 Z",
      "M 20 4 L 28 4 L 28 20 L 44 20 L 44 28 L 28 28 L 28 44 L 20 44 L 20 28 L 4 28 L 4 20 L 20 20 Z",
    ],
  },
  /** Sanpou: three-way meeting with diagonal third member. */
  "jp-sanpou-shikuchi": {
    viewBox: "0 0 48 48",
    fills: [
      { d: "M 4 22 L 24 22 L 24 28 L 4 28 Z", tone: "mid" },
      { d: "M 24 8 L 30 8 L 30 40 L 24 40 Z", tone: "dark" },
      { d: "M 24 22 L 42 12 L 44 16 L 28 28 L 24 28 Z", tone: "light" },
    ],
    paths: [
      "M 4 22 L 24 22 L 24 28 L 4 28 Z",
      "M 24 8 L 30 8 L 30 40 L 24 40 Z",
      "M 24 22 L 42 12 L 44 16 L 28 28",
    ],
  },
  /** Saoshachi: keyed scarf — straight tongue, matching socket, two stopper keys. */
  "jp-saoshachi-tsugi": {
    viewBox: "0 0 52 32",
    fills: [
      { d: "M 4 10 L 22 10 L 22 22 L 4 22 Z", tone: "mid" },
      { d: "M 22 13 L 34 13 L 34 19 L 22 19 Z", tone: "light" },
      { d: "M 34 10 L 48 10 L 48 22 L 34 22 Z", tone: "dark" },
    ],
    paths: [
      "M 4 10 L 22 10 L 22 22 L 4 22 Z",
      "M 22 13 L 34 13 L 34 19 L 22 19 Z",
      "M 34 10 L 48 10 L 48 22 L 34 22 Z",
      "M 26 11 L 28 21",
      "M 30 11 L 32 21",
    ],
  },
  /** Ari hozo: dovetailed tenon dropped into a socket open on top. */
  "jp-ari-hozo-sashi": {
    viewBox: "0 0 48 36",
    fills: [
      { d: "M 4 12 L 18 12 L 18 24 L 4 24 Z", tone: "mid" },
      { d: "M 18 10 L 28 14 L 28 22 L 18 26 Z", tone: "light" },
      { d: "M 28 8 L 44 8 L 44 28 L 28 28 L 28 22 L 32 22 L 32 14 L 28 14 Z", tone: "dark" },
    ],
    paths: [
      "M 4 12 L 18 12 L 18 24 L 4 24 Z",
      "M 18 10 L 28 14 L 28 22 L 18 26 Z",
      "M 28 8 L 44 8 L 44 28 L 28 28",
      "M 28 14 L 32 14 L 32 22 L 28 22",
    ],
  },
  /** Koshikake kamatsugi: gooseneck seat + neck into matching pocket (Seike). */
  "jp-koshikake-kamatsugi": {
    viewBox: "0 0 56 32",
    fills: [
      { d: "M 4 14 L 18 14 L 18 24 L 4 24 Z", tone: "mid" },
      { d: "M 18 18 L 26 18 L 26 24 L 18 24 Z", tone: "mid" },
      { d: "M 26 10 L 32 8 L 36 10 L 36 20 L 32 22 L 26 20 Z", tone: "light" },
      { d: "M 36 8 L 52 8 L 52 24 L 36 24 L 36 20 L 40 20 L 40 12 L 36 12 Z", tone: "dark" },
    ],
    paths: [
      "M 4 14 L 18 14 L 18 24 L 4 24 Z",
      "M 18 18 L 26 18 L 26 24 L 18 24",
      "M 26 10 L 32 8 L 36 10 L 36 20 L 32 22 L 26 20 Z",
      "M 36 8 L 52 8 L 52 24 L 36 24",
      "M 36 12 L 40 12 L 40 20 L 36 20",
    ],
  },
  /** Kanawa — 1:20 scarf elevation + centre pin gap (Sumiyoshi SPLICE 04). */
  "jp-kanawa-tsugi": {
    viewBox: "0 0 64 28",
    fills: [
      { d: "M 4 8 L 28 8 L 28 12 L 12 20 L 4 20 Z", tone: "mid" },
      { d: "M 30 8 L 36 8 L 36 20 L 30 20 Z", tone: "light" },
      { d: "M 38 8 L 60 8 L 60 20 L 46 20 L 38 12 Z", tone: "dark" },
    ],
    paths: [
      "M 4 8 L 28 8 L 28 12 L 12 20 L 4 20 Z",
      "M 30 8 L 36 8 L 36 20 L 30 20 Z",
      "M 38 8 L 60 8 L 60 20 L 46 20 L 38 12 Z",
      "M 28 12 L 38 12",
    ],
  },
  /** Stepped dovetail: flat lap then tip ari neck→tail (Sumiyoshi SPLICE 01). */
  "jp-ari-kake": {
    viewBox: "0 0 56 32",
    fills: [
      { d: "M 4 10 L 30 10 L 30 22 L 4 22 Z", tone: "mid" },
      { d: "M 30 12 L 36 8 L 42 8 L 42 24 L 36 24 L 30 20 Z", tone: "light" },
      { d: "M 30 8 L 52 8 L 52 16 L 42 16 L 42 8 Z", tone: "dark" },
      { d: "M 30 16 L 52 16 L 52 24 L 30 24 Z", tone: "dark" },
    ],
    paths: [
      "M 4 10 L 30 10 L 30 22 L 4 22",
      "M 30 12 L 36 8 L 42 8 L 42 24 L 36 24 L 30 20 Z",
      "M 30 8 L 52 8 L 52 24 L 30 24",
      "M 30 16 L 52 16",
    ],
  },
  /** Okkake — long 1:20 scarf with two pin marks (Sumiyoshi SPLICE 03). */
  "jp-okkake-daisen-tsugi": {
    viewBox: "0 0 64 28",
    fills: [
      { d: "M 4 8 L 32 8 L 32 12 L 16 20 L 4 20 Z", tone: "mid" },
      { d: "M 32 8 L 60 8 L 60 20 L 44 20 L 32 12 Z", tone: "dark" },
    ],
    paths: [
      "M 4 8 L 32 8 L 32 12 L 16 20 L 4 20 Z",
      "M 32 8 L 60 8 L 60 20 L 44 20 L 32 12 Z",
      "M 14 12 L 14 16",
      "M 50 12 L 50 16",
      "M 32 8 L 32 20",
    ],
  },
};

const BY_CATEGORY: Partial<Record<string, JoinerySchematic>> = {
  mortise: BY_ID["european-mortise-tenon"],
  shoulder: BY_ID["european-shoulder"],
  lap: BY_ID["european-half-lap"],
  bridle: BY_ID["european-bridle"],
  dovetail: BY_ID["european-through-dovetail"],
  finger: BY_ID["european-finger"],
  scarf: BY_ID["european-scarf"],
  dowel: BY_ID["european-dowel"],
  tongue: BY_ID["european-tongue-groove"],
  rabbet: BY_ID["european-rabbet"],
  biscuit: BY_ID["lamello-biscuit"],
  voxel: BY_ID["tsugite-voxel"],
  shikuchi: BY_ID["jp-igeta-shikuchi"],
  tsugite: BY_ID["jp-saoshachi-tsugi"],
};

export function joinerySchematic(id: string, category?: string): JoinerySchematic {
  return BY_ID[id] ?? (category ? BY_CATEGORY[category] : undefined) ?? FALLBACK;
}
