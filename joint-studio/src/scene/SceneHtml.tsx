import { useFrame, useThree } from "@react-three/fiber";
import { useLayoutEffect, useRef, type CSSProperties, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { Group, Vector3 } from "three";

const world = new Vector3();

/**
 * A DOM label in the WebGL view.
 * The nested React root is unmounted on the next turn, so React 19 is not
 * asked to unmount a root while it is still rendering.
 */
export function SceneHtml({
  position = [0, 0, 0],
  center = false,
  className,
  style,
  children,
}: {
  position?: [number, number, number];
  center?: boolean;
  className?: string;
  style?: CSSProperties;
  children: ReactNode;
}) {
  const { camera, gl, size } = useThree();
  const group = useRef<Group>(null);
  const elRef = useRef<HTMLDivElement | null>(null);
  const rootRef = useRef<Root | null>(null);

  useLayoutEffect(() => {
    const parent = gl.domElement.parentElement;
    if (!parent) return;
    const el = document.createElement("div");
    el.style.position = "absolute";
    el.style.top = "0";
    el.style.left = "0";
    el.style.pointerEvents = "none";
    parent.appendChild(el);
    const root = createRoot(el);
    elRef.current = el;
    rootRef.current = root;
    return () => {
      el.remove();
      elRef.current = null;
      rootRef.current = null;
      window.setTimeout(() => {
        root.unmount();
      }, 0);
    };
  }, [gl]);

  useLayoutEffect(() => {
    rootRef.current?.render(
      <div className={className} style={style}>
        {children}
      </div>,
    );
  });

  useFrame(() => {
    const el = elRef.current;
    const node = group.current;
    if (!el || !node) return;
    node.getWorldPosition(world);
    world.project(camera);
    const x = (world.x * 0.5 + 0.5) * size.width;
    const y = (-world.y * 0.5 + 0.5) * size.height;
    const anchor = center ? "translate(-50%, -50%) " : "";
    el.style.transform = `${anchor}translate(${x}px, ${y}px)`;
  });

  return <group ref={group} position={position} />;
}
