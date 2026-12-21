import { Canvas, type CanvasProps } from "@react-three/fiber";
import type { ReactNode } from "react";
import { ACESFilmicToneMapping, SRGBColorSpace } from "three";
import { SCENE_FRAMELOOP } from "./frameLoop";
import { SCENE_PAPER, SCENE_TONE_EXPOSURE } from "./materials";
import { StudioLights } from "./StudioLights";

export type SceneBayProps = {
  children: ReactNode;
  camera?: CanvasProps["camera"];
  className?: string;
  /** When set, remounts the canvas (e.g. kitchen walk mode). */
  canvasKey?: string | number;
  contact?: boolean;
  contactPosition?: [number, number, number];
  contactScale?: number;
  /** Skip shared lights when the caller provides its own (rare). */
  lights?: boolean;
  background?: string;
  /** Fires when a click misses every interactive mesh (sketch Select fallback). */
  onPointerMissed?: CanvasProps["onPointerMissed"];
  /**
   * Leaf test id on the canvas frame. It is on the element before WebGL children mount,
   * so a picture can be found before the first frame.
   */
  testId?: string;
  /** How many pieces the frame is showing. */
  pieceCount?: number;
  /**
   * When true, sketch solids, structure parts, and furniture win over the house
   * shell so walls and ceilings do not steal the pick.
   */
  preferInteriorPicks?: boolean;
};

export function SceneBay({
  children,
  camera,
  className,
  canvasKey,
  contact = true,
  contactPosition,
  contactScale,
  lights = true,
  background = SCENE_PAPER,
  onPointerMissed,
  preferInteriorPicks = false,
  testId,
  pieceCount,
}: SceneBayProps) {
  const frameProps: Record<string, string> = {};
  if (testId) frameProps["data-testid"] = testId;
  if (pieceCount != null) frameProps["data-piece-count"] = String(pieceCount);
  return (
    <Canvas
      key={canvasKey}
      frameloop={SCENE_FRAMELOOP}
      className={className}
      {...(frameProps as CanvasProps)}
      camera={camera}
      dpr={[1, 2]}
      shadows
      gl={{ antialias: true }}
      onPointerMissed={onPointerMissed}
      onCreated={({ gl }) => {
        gl.toneMapping = ACESFilmicToneMapping;
        gl.toneMappingExposure = SCENE_TONE_EXPOSURE;
        gl.outputColorSpace = SRGBColorSpace;
      }}
    >
      <color attach="background" args={[background]} />
      {lights ? (
        <StudioLights
          contact={contact}
          contactPosition={contactPosition}
          contactScale={contactScale}
        />
      ) : null}
      {children}
    </Canvas>
  );
}
