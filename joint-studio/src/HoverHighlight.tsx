import { HOVER_FACE_COLOR, boxEdges } from "@joint-studio/core";
import { Line } from "@react-three/drei";
import { useLayoutEffect, useMemo, useRef } from "react";
import {
  BufferAttribute,
  BufferGeometry,
  DoubleSide,
  type LineSegments as LineSegmentsType,
} from "three";

/** Dark shaded face(s) showing the voxel column(s) that push/pull will edit. */
export function HoverHighlight({
  quads,
}: {
  quads: Array<Array<[number, number, number]>>;
}) {
  if (!quads.length) return null;
  return (
    <group>
      {quads.map((corners, i) => (
        <HoverQuad key={i} corners={corners} active={false} />
      ))}
    </group>
  );
}

/** Ghosts for every reachable pull height in both directions along the sliding axis. */
export function PullCandidateGhosts({
  candidates,
}: {
  candidates: Array<{
    height: number;
    current: boolean;
    quads: Array<Array<[number, number, number]>>;
    boxes?: Array<Array<[number, number, number]>>;
  }>;
}) {
  return (
    <group>
      {candidates.map((c) => {
        if (c.current) {
          return c.quads.map((corners, i) => (
            <HoverQuad key={`cur-${c.height}-${i}`} corners={corners} active />
          ));
        }
        // Full dashed voxel boxes in raise AND lower directions
        const boxes = c.boxes?.length
          ? c.boxes
          : c.quads.map((q) => extrudeFallback(q));
        return boxes.map((corners, i) => (
          <DashedVoxelBox key={`cand-${c.height}-${i}`} corners={corners} />
        ));
      })}
    </group>
  );
}

function extrudeFallback(
  quad: Array<[number, number, number]>,
): Array<[number, number, number]> {
  if (quad.length < 4) return quad;
  const a = quad[0];
  const b = quad[1];
  const d = quad[3];
  // Infer face normal from edges and extrude 1 unit
  const ux = b[0] - a[0];
  const uy = b[1] - a[1];
  const uz = b[2] - a[2];
  const vx = d[0] - a[0];
  const vy = d[1] - a[1];
  const vz = d[2] - a[2];
  let nx = uy * vz - uz * vy;
  let ny = uz * vx - ux * vz;
  let nz = ux * vy - uy * vx;
  const len = Math.hypot(nx, ny, nz) || 1;
  nx /= len;
  ny /= len;
  nz /= len;
  const top = quad.slice(0, 4).map((p) => [...p] as [number, number, number]);
  const bot = top.map(
    (p) => [p[0] - nx, p[1] - ny, p[2] - nz] as [number, number, number],
  );
  return [...bot, ...top];
}

function HoverQuad({
  corners,
  active = false,
}: {
  corners: Array<[number, number, number]>;
  active?: boolean;
}) {
  const geom = useMemo(() => {
    const g = new BufferGeometry();
    const pos = new Float32Array(12);
    for (let i = 0; i < 4; i++) {
      pos[i * 3] = corners[i][0];
      pos[i * 3 + 1] = corners[i][1];
      pos[i * 3 + 2] = corners[i][2];
    }
    g.setAttribute("position", new BufferAttribute(pos, 3));
    g.setIndex([0, 1, 2, 0, 2, 3]);
    g.computeVertexNormals();
    return g;
  }, [corners]);

  const loop = useMemo(
    () => [...corners, corners[0]] as Array<[number, number, number]>,
    [corners],
  );

  return (
    <group>
      {/* Visual only — must not steal pointer hits from the joint mesh (drag/pull). */}
      <mesh geometry={geom} renderOrder={20} raycast={() => null}>
        <meshBasicMaterial
          color={active ? "#111111" : HOVER_FACE_COLOR}
          transparent
          opacity={active ? 0.9 : 0.78}
          side={DoubleSide}
          depthTest={false}
          depthWrite={false}
        />
      </mesh>
      <Line
        points={loop}
        color={active ? "#f1c40f" : "#222222"}
        lineWidth={active ? 3 : 2.2}
        depthTest={false}
        renderOrder={21}
      />
    </group>
  );
}

/** 12-edge dashed voxel — uses LineDashedMaterial so every candidate is visible. */
function DashedVoxelBox({
  corners,
}: {
  corners: Array<[number, number, number]>;
}) {
  const ref = useRef<LineSegmentsType>(null);
  const geom = useMemo(() => {
    const edges = boxEdges(corners);
    const positions = new Float32Array(edges.length * 2 * 3);
    let o = 0;
    for (const [a, b] of edges) {
      positions[o++] = a[0];
      positions[o++] = a[1];
      positions[o++] = a[2];
      positions[o++] = b[0];
      positions[o++] = b[1];
      positions[o++] = b[2];
    }
    const g = new BufferGeometry();
    g.setAttribute("position", new BufferAttribute(positions, 3));
    return g;
  }, [corners]);

  useLayoutEffect(() => {
    const line = ref.current;
    if (!line) return;
    line.computeLineDistances();
  }, [geom]);

  return (
    <lineSegments ref={ref} geometry={geom} renderOrder={19} raycast={() => null}>
      <lineDashedMaterial
        color="#666666"
        dashSize={0.12}
        gapSize={0.08}
        depthTest={false}
        toneMapped={false}
      />
    </lineSegments>
  );
}
