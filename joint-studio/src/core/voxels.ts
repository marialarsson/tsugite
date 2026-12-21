import type { Axis } from "./types.js";

/** dim³ voxel labels from height fields (ported from Geometries.mat_from_fields). */
export function matFromFields(heightFields: number[][][], slidingAxis: Axis): number[][][] {
  const dim = heightFields[0]?.length ?? 0;
  const mat: number[][][] = Array.from({ length: dim }, () =>
    Array.from({ length: dim }, () => Array.from({ length: dim }, () => 0)),
  );

  for (let i = 0; i < dim; i++) {
    for (let j = 0; j < dim; j++) {
      for (let k = 0; k < dim; k++) {
        const ind3d = insertAxis([i, j], slidingAxis, k);
        let owner = heightFields.length;
        for (let n = 0; n < heightFields.length; n++) {
          if (k < heightFields[n][i][j]) {
            owner = n;
            break;
          }
          owner = n + 1;
        }
        mat[ind3d[0]][ind3d[1]][ind3d[2]] = owner;
      }
    }
  }
  return mat;
}

export function insertAxis(xy: [number, number], ax: Axis, value: number): [number, number, number] {
  const out: number[] = [xy[0], xy[1]];
  out.splice(ax, 0, value);
  return [out[0], out[1], out[2]];
}

export function getVoxel(mat: number[][][], i: number, j: number, k: number): number {
  return mat[i][j][k];
}

export function dimOf(mat: number[][][]): number {
  return mat.length;
}
