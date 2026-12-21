/**
 * Dense linear solve for small beam frames.
 * A kitchen frame is hundreds of beam degrees of freedom; that stays dense and on the CPU.
 */

/** Solve `matrix * x = rhs`. Throws `singular-frame` when a pivot vanishes. */
export function solveLinearSystem(matrix: number[][], rhs: number[]): number[] {
  const n = rhs.length;
  if (matrix.length !== n) throw new Error("singular-frame");
  if (n === 0) return [];
  const a = matrix.map((row, i) => {
    if (row.length !== n) throw new Error("singular-frame");
    const copy = row.slice();
    copy.push(rhs[i] ?? 0);
    return copy;
  });
  let scale = 0;
  for (const row of a) {
    for (let col = 0; col < n; col++) scale = Math.max(scale, Math.abs(row[col] ?? 0));
  }
  if (scale === 0) throw new Error("singular-frame");
  const tol = 1e-12 * scale;
  for (let col = 0; col < n; col++) {
    let pivot = col;
    let best = Math.abs(a[col]?.[col] ?? 0);
    for (let row = col + 1; row < n; row++) {
      const value = Math.abs(a[row]?.[col] ?? 0);
      if (value > best) {
        best = value;
        pivot = row;
      }
    }
    if (best <= tol) throw new Error("singular-frame");
    if (pivot !== col) {
      const swap = a[col]!;
      a[col] = a[pivot]!;
      a[pivot] = swap;
    }
    const div = a[col]![col]!;
    for (let row = col + 1; row < n; row++) {
      const factor = (a[row]![col] ?? 0) / div;
      if (factor === 0) continue;
      const target = a[row]!;
      const source = a[col]!;
      for (let k = col; k <= n; k++) target[k] = (target[k] ?? 0) - factor * (source[k] ?? 0);
    }
  }
  const x = new Array<number>(n).fill(0);
  for (let row = n - 1; row >= 0; row--) {
    let sum = a[row]![n] ?? 0;
    for (let k = row + 1; k < n; k++) sum -= (a[row]![k] ?? 0) * (x[k] ?? 0);
    const diag = a[row]![row] ?? 0;
    if (Math.abs(diag) <= tol) throw new Error("singular-frame");
    x[row] = sum / diag;
  }
  return x;
}
