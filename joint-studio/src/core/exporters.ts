import type { FabSettings, JointParams } from "./types.js";
import { generateToolpaths, type MillVertex, type TimberToolpath } from "./milling.js";

export type ExporterId = "grbl-gcode" | "roland-nc" | "shopbot-sbp";

export interface ExportResult {
  files: Record<string, string>;
  extension: string;
}

export interface CncExporter {
  id: ExporterId;
  extension: string;
  export(params: JointParams, paths?: TimberToolpath[]): ExportResult;
}

function formatGrbl(path: TimberToolpath, fab: FabSettings): string {
  const lines = [
    `; WoodStruct GRBL — timber ${path.label}`,
    `; dia=${fab.bitDiameterMm} tol=${fab.toleranceMm}`,
    "G21",
    "G90",
    "G17",
    `M3 S${Math.round(fab.spindleRpm)}`,
  ];
  for (const v of path.vertices) {
    lines.push(formatMove("gcode", v, fab));
  }
  lines.push("M5", "G0 X0 Y0", "M2");
  return `${lines.join("\n")}\n`;
}

function formatNc(path: TimberToolpath, fab: FabSettings): string {
  // Roland-style dialect closely mirrors gcode in the legacy app.
  return formatGrbl(path, fab).replace(/GRBL/g, "NC");
}

function formatSbp(path: TimberToolpath, fab: FabSettings): string {
  const lines = [
    `' WoodStruct ShopBot — timber ${path.label}`,
    "SA",
    `TR,${fab.spindleRpm}`,
    "C6",
    `MS,${(fab.feedMmMin / 25.4).toFixed(3)},${(fab.feedMmMin / 25.4).toFixed(3)}`,
  ];
  for (const v of path.vertices) {
    const x = (v.x / 25.4).toFixed(4);
    const y = (v.y / 25.4).toFixed(4);
    const z = (v.z / 25.4).toFixed(4);
    lines.push(v.rapid ? `J3,${x},${y},${z}` : `M3,${x},${y},${z}`);
  }
  lines.push("SO,1,0", "END");
  return `${lines.join("\n")}\n`;
}

function formatMove(kind: "gcode", v: MillVertex, fab: FabSettings): string {
  void kind;
  const xyz = `X${v.x.toFixed(3)} Y${v.y.toFixed(3)} Z${v.z.toFixed(3)}`;
  if (v.rapid) return `G0 ${xyz}`;
  if (v.arc && fab.arcInterpolation) {
    const cmd = v.arc.clockwise ? "G2" : "G3";
    return `${cmd} ${xyz} I${v.arc.i.toFixed(3)} J${v.arc.j.toFixed(3)} F${fab.feedMmMin}`;
  }
  return `G1 ${xyz} F${fab.feedMmMin}`;
}

function exportWith(
  params: JointParams,
  formatter: (p: TimberToolpath, fab: FabSettings) => string,
  extension: string,
  paths?: TimberToolpath[],
): ExportResult {
  const toolpaths = paths ?? generateToolpaths(params);
  const files: Record<string, string> = {};
  for (const p of toolpaths) {
    files[p.label] = formatter(p, params.fab);
  }
  return { files, extension };
}

export const grblExporter: CncExporter = {
  id: "grbl-gcode",
  extension: "gcode",
  export: (params, paths) => exportWith(params, formatGrbl, "gcode", paths),
};

export const ncExporter: CncExporter = {
  id: "roland-nc",
  extension: "nc",
  export: (params, paths) => exportWith(params, formatNc, "nc", paths),
};

export const sbpExporter: CncExporter = {
  id: "shopbot-sbp",
  extension: "sbp",
  export: (params, paths) => exportWith(params, formatSbp, "sbp", paths),
};

export const exporterRegistry: Record<ExporterId, CncExporter> = {
  "grbl-gcode": grblExporter,
  "roland-nc": ncExporter,
  "shopbot-sbp": sbpExporter,
};

export function exportCnc(params: JointParams, id?: ExporterId): ExportResult {
  const exporter = exporterRegistry[id ?? params.fab.exporterId] ?? grblExporter;
  return exporter.export(params);
}
