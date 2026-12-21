import type { JointMemberRole, StockPiece } from "./types.js";

export function roundMm(n: number, digits = 3): number {
  const f = 10 ** digits;
  return Math.round(n * f) / f;
}

export function requirePositiveStock(stock: StockPiece): void {
  if (stock.widthMm <= 0 || stock.thicknessMm <= 0 || stock.lengthMm <= 0) {
    throw new Error(`Stock ${stock.id} dimensions must be positive`);
  }
}

/** Smallest cross-section edge — common scale base for Japanese square-timber joints. */
export function minCrossSectionMm(stock: StockPiece): number {
  return Math.min(stock.widthMm, stock.thicknessMm);
}

export function assignRoles(
  stock: StockPiece[],
  roles: JointMemberRole[],
): Array<StockPiece & { role: JointMemberRole }> {
  if (stock.length < roles.length) {
    throw new Error(`Joint needs ${roles.length} stock pieces, got ${stock.length}`);
  }
  const used = new Set<string>();
  const out: Array<StockPiece & { role: JointMemberRole }> = [];

  for (const role of roles) {
    const hinted = stock.find((s) => s.role === role && !used.has(s.id));
    const next = hinted ?? stock.find((s) => !used.has(s.id));
    if (!next) throw new Error(`Could not assign stock for role ${role}`);
    used.add(next.id);
    requirePositiveStock(next);
    out.push({ ...next, role });
  }
  return out;
}

/** Default clearance as a fraction of the governing size (OpenSCAD leeway pattern). */
export function defaultLeewayMm(sizeMm: number, fraction = 0.03): number {
  return roundMm(Math.max(0.1, sizeMm * fraction));
}
