import { ContactShadows } from "@react-three/drei";
import { useLayoutEffect, useRef, type ReactNode } from "react";
import type { Group, Object3D } from "three";

/** Shadows must not steal Select / paint hits on thin boards. */
function NonPickable({ children }: { children: ReactNode }) {
  const ref = useRef<Group>(null);
  useLayoutEffect(() => {
    const root = ref.current;
    if (!root) return;
    root.traverse((obj: Object3D) => {
      obj.raycast = () => null;
    });
  });
  return <group ref={ref}>{children}</group>;
}

export function StudioLights({
  contact = true,
  contactPosition = [0, 0.002, 0],
  contactScale = 28,
}: {
  contact?: boolean;
  contactPosition?: [number, number, number];
  contactScale?: number;
}) {
  return (
    <>
      <hemisphereLight args={["#f4f6f8", "#8a8f98", 0.7]} />
      <ambientLight intensity={0.32} />
      <directionalLight
        position={[7, 12, 5]}
        intensity={1.22}
        castShadow
        shadow-mapSize={[2048, 2048]}
        shadow-camera-far={48}
        shadow-camera-left={-18}
        shadow-camera-right={18}
        shadow-camera-top={18}
        shadow-camera-bottom={-18}
      />
      <directionalLight position={[-5, 4, -6]} intensity={0.38} />
      {contact ? (
        <NonPickable>
          <ContactShadows
            position={contactPosition}
            opacity={0.38}
            scale={contactScale}
            blur={2.4}
            far={16}
            color="#1a1410"
          />
        </NonPickable>
      ) : null}
    </>
  );
}
