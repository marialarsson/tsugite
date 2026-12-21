import { useLayoutEffect, useMemo } from "react";
import type { MaterialPreset } from "./materials";
import { createWoodGrainTexture, grainRepeatFor, useWoodGrain } from "./WoodGrain";

/** Shared meshStandardMaterial from a preset (optional grain map, glass). */
export function StudioMaterial({
  preset,
  color,
  selected = false,
  opacity = 1,
  flatShading = false,
  vertexColors = false,
  glass = false,
  grainWidthMm,
  grainHeightMm,
  grainAlongUp = true,
}: {
  preset: MaterialPreset;
  /** Override preset colour (e.g. finish catalogue). */
  color?: string;
  selected?: boolean;
  opacity?: number;
  flatShading?: boolean;
  vertexColors?: boolean;
  /** Clear glazing — transmits, no grain, does not write depth. */
  glass?: boolean;
  /** Member size in millimetres so grain UV stays honest on stiles and leaves. */
  grainWidthMm?: number;
  grainHeightMm?: number;
  /** Fibres follow the longest edge. False turns them along the face instead of up. */
  grainAlongUp?: boolean;
}) {
  const shared = useWoodGrain(1);
  const sized = grainWidthMm != null && grainHeightMm != null;
  const [repeatX, repeatY] = sized
    ? grainAlongUp
      ? grainRepeatFor(grainWidthMm, grainHeightMm)
      : grainRepeatFor(grainHeightMm, grainWidthMm)
    : [0, 0];
  const grain = useMemo(() => {
    if (!preset.grain || glass || vertexColors) return null;
    if (!sized) return shared;
    const clone = createWoodGrainTexture(1).clone();
    clone.repeat.set(repeatX, repeatY);
    clone.center.set(0.5, 0.5);
    clone.rotation = grainAlongUp ? 0 : Math.PI / 2;
    clone.needsUpdate = true;
    return clone;
  }, [preset.grain, glass, vertexColors, sized, repeatX, repeatY, grainAlongUp, shared]);

  useLayoutEffect(() => {
    if (!grain || grain === shared) return;
    return () => {
      grain.dispose();
    };
  }, [grain, shared]);

  const shown = selected ? "#3d6fe0" : (color ?? preset.color);
  if (glass) {
    return (
      <meshPhysicalMaterial
        color={selected ? shown : (color ?? "#cfe4ec")}
        roughness={0.04}
        metalness={0.02}
        transmission={0.86}
        thickness={0.018}
        ior={1.5}
        emissive={selected ? "#2f5fe0" : "#000000"}
        emissiveIntensity={selected ? 0.28 : 0}
        transparent
        opacity={Math.min(1, opacity)}
        depthWrite={false}
        flatShading={flatShading}
        vertexColors={vertexColors}
      />
    );
  }

  return (
    <meshStandardMaterial
      color={shown}
      map={selected ? undefined : (grain ?? undefined)}
      roughness={preset.roughness}
      metalness={preset.metalness}
      emissive={selected ? "#2f5fe0" : "#000000"}
      emissiveIntensity={selected ? 0.4 : 0}
      transparent={opacity < 1}
      opacity={opacity}
      flatShading={flatShading}
      vertexColors={vertexColors}
      depthWrite
    />
  );
}
