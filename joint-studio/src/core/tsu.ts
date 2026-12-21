import {
  defaultFab,
  type Axis,
  type FabSettings,
  type FixedSide,
  type JointParams,
} from "./types.js";

/** Parse legacy Tsugite `.tsu` text into joint params. */
export function parseTsu(text: string): JointParams {
  const lines = text.split(/\r?\n/);
  let sax: Axis = 2;
  let noc = 2;
  let dim = 3;
  let ang = 0;
  let dx = 44;
  let dy = 44;
  let dz = 44;
  const fab: FabSettings = defaultFab();
  let fixedSides: FixedSide[][] = [
    [{ ax: 2, dir: 0 }],
    [{ ax: 2, dir: 1 }],
  ];
  const hfRows: number[][] = [];
  let readingHf = false;

  for (const raw of lines) {
    const line = raw.trim();
    if (!line) continue;
    const items = line.split(/\s+/);
    const key = items[0];

    if (readingHf) {
      // Rows may use commas and optional ":" separators (legacy quirk).
      const chunks = line.split(":");
      for (const chunk of chunks) {
        const row = chunk
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean)
          .map((s) => Number(s));
        if (row.length) hfRows.push(row);
      }
      continue;
    }

    switch (key) {
      case "SAX":
        sax = Number(items[1]) as Axis;
        break;
      case "NOT":
        noc = Number(items[1]);
        break;
      case "RES":
        dim = Number(items[1]);
        break;
      case "ANG":
        ang = Number(items[1]);
        break;
      case "TDX":
        dx = Number(items[1]);
        break;
      case "TDY":
        dy = Number(items[1]);
        break;
      case "TDZ":
        dz = Number(items[1]);
        break;
      case "DIA":
        fab.bitDiameterMm = Number(items[1]);
        break;
      case "TOL":
        fab.toleranceMm = Number(items[1]);
        break;
      case "SPE":
        fab.feedMmMin = Number(items[1]);
        break;
      case "SPI":
        fab.spindleRpm = Number(items[1]);
        break;
      case "INC":
        fab.incremental = items[1] === "True";
        break;
      case "FIN":
        fab.arcInterpolation = items[1] === "True";
        break;
      case "ALN":
        fab.alignAxis = Number(items[1]);
        break;
      case "EXT":
        fab.exporterId =
          items[1] === "sbp"
            ? "shopbot-sbp"
            : items[1] === "nc"
              ? "roland-nc"
              : "grbl-gcode";
        break;
      case "FSS":
        fixedSides = parseFixedSides(items[1] ?? "");
        break;
      case "HFS":
        readingHf = true;
        break;
      default:
        break;
    }
  }

  const heightFields = rowsToHeightFields(hfRows, noc - 1, dim);

  return {
    slidingAxis: sax,
    timberCount: noc,
    resolution: dim,
    angleDeg: ang,
    timberDimsMm: [dx, dy, dz],
    fixedSides,
    heightFields,
    fab: { ...fab, exporterId: "grbl-gcode" },
  };
}

function parseFixedSides(sideStr: string): FixedSide[][] {
  if (!sideStr) return [];
  return sideStr.split(":").map((tim) =>
    tim.split(".").map((pair) => {
      const [ax, dir] = pair.split(",").map((v) => Number(v));
      return { ax: ax as Axis, dir: dir as 0 | 1 };
    }),
  );
}

function rowsToHeightFields(rows: number[][], count: number, dim: number): number[][][] {
  if (rows.length === 0) {
    return Array.from({ length: count }, () =>
      Array.from({ length: dim }, () => Array.from({ length: dim }, () => 0)),
    );
  }

  // Some files pack one HF as dim rows; others use one line with ":" between rows.
  const fields: number[][][] = [];
  let cursor = 0;
  for (let n = 0; n < count; n++) {
    const hf: number[][] = [];
    for (let r = 0; r < dim; r++) {
      const row = rows[cursor++] ?? Array.from({ length: dim }, () => 0);
      // If a "row" is longer than dim, it may actually be multiple rows joined — already split by parse.
      hf.push(row.slice(0, dim));
      while (hf[r].length < dim) hf[r].push(0);
    }
    fields.push(hf);
  }
  return fields;
}
