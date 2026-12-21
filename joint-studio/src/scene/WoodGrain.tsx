import { DataTexture, LinearFilter, RepeatWrapping, RGBAFormat, UnsignedByteType } from "three";

const cache = new Map<string, DataTexture>();

/**
 * Offline procedural grain — fine longitudinal fibres, low contrast.
 * A loud sine wave across a whole leaf fails the drawing standard.
 */
export function createWoodGrainTexture(seed = 1, size = 256): DataTexture {
  const key = `${seed}:${size}`;
  const hit = cache.get(key);
  if (hit) return hit;
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = (y * size + x) * 4;
      // Fibre runs along Y (stile height). Soft lateral wobble, no cartoon bands.
      const fibre = Math.sin(x * 0.55 + seed * 1.7) * 0.35
        + Math.sin(x * 1.9 + y * 0.02 + seed) * 0.2
        + Math.sin(x * 4.1 + seed * 3) * 0.12;
      const pore = ((x * 29 + y * 17 + seed * 11) % 47) / 47;
      const streak = Math.sin(y * 0.08 + fibre * 2.4) * 0.15;
      const v = 198 + fibre * 10 + streak * 6 + (pore - 0.5) * 8;
      const c = Math.max(175, Math.min(225, v));
      data[i] = c;
      data[i + 1] = c - 18;
      data[i + 2] = c - 36;
      data[i + 3] = 255;
    }
  }
  const tex = new DataTexture(data, size, size, RGBAFormat, UnsignedByteType);
  tex.wrapS = RepeatWrapping;
  tex.wrapT = RepeatWrapping;
  tex.magFilter = LinearFilter;
  tex.minFilter = LinearFilter;
  // Dense enough that a 40 mm stile still shows fibres, not one stretched wave.
  tex.repeat.set(4, 6);
  tex.needsUpdate = true;
  cache.set(key, tex);
  return tex;
}

/** Shared grain texture for the React tree. */
export function useWoodGrain(seed = 1): DataTexture {
  return createWoodGrainTexture(seed);
}

/** Repeat that keeps grain scale honest for a member size in millimetres. */
export function grainRepeatFor(sizeXMm: number, sizeYMm: number): [number, number] {
  const along = Math.max(0.6, sizeXMm / 120);
  const up = Math.max(0.8, sizeYMm / 180);
  return [along, up];
}
