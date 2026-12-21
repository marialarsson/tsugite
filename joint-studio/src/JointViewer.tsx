import { Line, OrbitControls } from "@react-three/drei";
import { type ThreeEvent, useThree } from "@react-three/fiber";
import {
  OVERLAY_COLORS,
  parseTimberCode,
  pickJointFaceFromWorld,
  timberBodyColor,
  type Assembly,
  type FeedbackOverlays,
  type JointParams,
  type LineGeometry,
  type MeshData,
  type StabilityIssue,
} from "@joint-studio/core";
import { useMemo, useRef } from "react";
import { BufferAttribute, BufferGeometry } from "three";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import { FrameStabilityTint } from "./FrameStabilityTint";
import { HoverHighlight, PullCandidateGhosts } from "./HoverHighlight";
import { LineDrawing } from "./LineDrawing";
import { ROLE_PRESETS, SceneBay, SceneHtml, StudioMaterial } from "./scene";

export interface FacePick {
  cell: [number, number, number];
  /** Height-field indices orthogonal to the sliding axis. */
  face: [number, number];
  timber: number;
  faceAx: 0 | 1 | 2;
  faceDir: 0 | 1;
}

export interface SuggestionPreview {
  added: Array<{ timber: number; cell: [number, number, number] }>;
  removed: Array<{ timber: number; cell: [number, number, number] }>;
  origin: number;
}

export function JointViewer({
  mesh,
  lineGeometry,
  pathPreviews,
  overlays,
  showFeedback,
  showContactTextures,
  showFrictionTextures,
  suggestionPreview,
  timberLabels,
  jointParams,
  catalogJointId,
  openRatio,
  hoverQuads,
  pullCandidates,
  editing,
  stabilityTintActive,
  frameAssembly,
  stabilityIssues,
  onFaceActivate,
  onFaceNudge,
  onFaceHover,
  onTimberAction,
}: {
  mesh: MeshData;
  lineGeometry?: LineGeometry | null;
  pathPreviews?: Float32Array[];
  overlays?: FeedbackOverlays | null;
  showFeedback?: boolean;
  showContactTextures?: boolean;
  showFrictionTextures?: boolean;
  suggestionPreview?: SuggestionPreview | null;
  /** Human timber codes at stub tips (T-01…) — badges match per-timber wood tones */
  timberLabels?: Array<{ code: string; position: [number, number, number] }>;
  /** Needed so picking undoes open-joint timber offsets. */
  jointParams: Pick<
    JointParams,
    "resolution" | "slidingAxis" | "timberCount" | "fixedSides" | "heightFields"
  >;
  /** When set, the scene shows a catalog parametric preview (not voxels). */
  catalogJointId?: string | null;
  openRatio?: number;
  /** Dark shaded push/pull target faces (Show.selected). */
  hoverQuads?: Array<Array<[number, number, number]>>;
  /** Ghosts at every reachable height while a pull edit session is active. */
  pullCandidates?: Array<{
    height: number;
    current: boolean;
    quads: Array<Array<[number, number, number]>>;
  }>;
  editing?: boolean;
  /** True when unwaived geometric stability issues tint named members. */
  stabilityTintActive?: boolean;
  /** Frame geometry for geometric stability tint (epic 33). */
  frameAssembly?: Assembly | null;
  stabilityIssues?: StabilityIssue[];
  /** Pointer-down / double-click starts pull edit on this face. */
  onFaceActivate?: (pick: FacePick, opts: { shift: boolean }) => void;
  /** During drag (or ←/→), step height by ±1. */
  onFaceNudge?: (delta: -1 | 1) => void;
  onFaceHover?: (pick: FacePick | null, opts: { shift: boolean }) => void;
  onTimberAction?: (timber: number, action: "to-t" | "flip-l" | "rotate") => void;
}) {
  return (
    <div
      className="scene-bay"
      data-testid="joint-scene"
      data-catalog-joint={catalogJointId ?? undefined}
      data-open-joint={(openRatio ?? 0) > 0.5 ? "true" : "false"}
      data-open-ratio={String(Math.round((openRatio ?? 0) * 100) / 100)}
      data-stability-tint={stabilityTintActive ? "true" : undefined}
    >
      <SceneBay
        canvasKey={catalogJointId ?? "voxel"}
        camera={{
          position:
            catalogJointId === "jp-kanawa-tsugi" || catalogJointId === "jp-okkake-daisen-tsugi"
              ? [40, 22, 46]
              : [11, 8, 13],
          fov: 38,
        }}
        contactPosition={[0, -0.02, 0]}
        contactScale={36}
      >
        <JointMesh
          mesh={mesh}
          jointParams={jointParams}
          openRatio={openRatio ?? 0}
          editing={!!editing}
          onFaceActivate={onFaceActivate}
          onFaceNudge={onFaceNudge}
          onFaceHover={onFaceHover}
          onTimberAction={onTimberAction}
        />
        {frameAssembly && stabilityIssues && stabilityIssues.length > 0 ? (
          <FrameStabilityTint assembly={frameAssembly} issues={stabilityIssues} />
        ) : null}
        {/* Always show hover mark; layer candidate ghosts on top while editing */}
        {hoverQuads && hoverQuads.length > 0 && !pullCandidates?.length && (
          <HoverHighlight quads={hoverQuads} />
        )}
        {pullCandidates && pullCandidates.length > 0 && (
          <PullCandidateGhosts candidates={pullCandidates} />
        )}
        {lineGeometry && (
          <LineDrawing
            lines={lineGeometry}
            showOrientationArrows={!showFeedback}
          />
        )}
        {timberLabels?.map((t) => (
          <SceneHtml key={t.code} position={t.position} center style={{ pointerEvents: "none" }}>
            <span
              className="timber-id-badge"
              data-testid={`timber-label-${t.code}`}
              style={timberBadgeStyle(t.code)}
            >
              {t.code}
            </span>
          </SceneHtml>
        ))}
        {overlays && (showFeedback || showContactTextures || showFrictionTextures) && (
          <FeedbackOverlayGroup
            overlays={overlays}
            showDiagnostics={!!showFeedback}
            showContact={!!showContactTextures}
            showFriction={!!showFrictionTextures}
          />
        )}
        {suggestionPreview && <SuggestionGhost preview={suggestionPreview} />}
        {pathPreviews?.map((pts, i) =>
          pts.length >= 6 ? (
            <Line
              key={i}
              points={toPoints(pts)}
              color={["#c0392b", "#27ae60", "#2980b9", "#8e44ad"][i % 4]}
              lineWidth={2}
            />
          ) : null,
        )}
        <OrbitControls makeDefault enablePan enableZoom zoomToCursor />
      </SceneBay>
    </div>
  );
}

function toPoints(arr: Float32Array): Array<[number, number, number]> {
  const out: Array<[number, number, number]> = [];
  for (let i = 0; i + 2 < arr.length; i += 3) {
    out.push([arr[i], arr[i + 1], arr[i + 2]]);
  }
  return out;
}

/** Badge fill matches the timber body tone (dark text on light oak, light on walnut). */
function timberBadgeStyle(code: string): { background: string; color: string } {
  const idx = parseTimberCode(code) ?? 0;
  const [r, g, b] = timberBodyColor(idx);
  const luma = 0.299 * r + 0.587 * g + 0.114 * b;
  return {
    background: `rgb(${Math.round(r * 255)} ${Math.round(g * 255)} ${Math.round(b * 255)})`,
    color: luma > 0.55 ? "#1a1410" : "#f4f1ea",
  };
}

function JointMesh({
  mesh,
  jointParams,
  openRatio,
  editing,
  onFaceActivate,
  onFaceNudge,
  onFaceHover,
  onTimberAction,
}: {
  mesh: MeshData;
  jointParams: Pick<
    JointParams,
    "resolution" | "slidingAxis" | "timberCount" | "fixedSides" | "heightFields"
  >;
  openRatio: number;
  editing: boolean;
  onFaceActivate?: (pick: FacePick, opts: { shift: boolean }) => void;
  onFaceNudge?: (delta: -1 | 1) => void;
  onFaceHover?: (pick: FacePick | null, opts: { shift: boolean }) => void;
  onTimberAction?: (timber: number, action: "to-t" | "flip-l" | "rotate") => void;
}) {
  const { controls } = useThree() as { controls: OrbitControlsImpl | null };
  const geometry = useMemo(() => {
    const g = new BufferGeometry();
    g.setAttribute("position", new BufferAttribute(mesh.positions, 3));
    g.setAttribute("normal", new BufferAttribute(mesh.normals, 3));
    g.setAttribute("color", new BufferAttribute(mesh.colors, 3));
    g.setIndex(new BufferAttribute(mesh.indices, 1));
    g.computeBoundingBox();
    return g;
  }, [mesh]);

  const lastHover = useRef<string>("");
  const drag = useRef<{
    y: number;
    armed: boolean;
  } | null>(null);

  function pickFromEvent(e: {
    point: { x: number; y: number; z: number };
    face?: { normal: { x: number; y: number; z: number; getComponent: (i: number) => number } } | null;
  }): FacePick | null {
    const n = e.face?.normal;
    if (!n) return null;
    // Ray hits are in world space; when the joint is open each timber is offset,
    // so reverse that offset before mapping back into the joint cube.
    return pickJointFaceFromWorld(
      jointParams,
      [e.point.x, e.point.y, e.point.z],
      [n.x, n.y, n.z],
      openRatio,
    );
  }

  function reportHover(pick: FacePick | null, shift: boolean) {
    if (!onFaceHover || drag.current?.armed) return;
    // While editing, keep the locked face marked — don't clear on pointer out.
    if (editing && !pick) return;
    if (!pick) {
      if (lastHover.current !== "") {
        lastHover.current = "";
        onFaceHover(null, { shift });
      }
      return;
    }
    const key = `${pick.timber}:${pick.face[0]},${pick.face[1]}:${pick.faceAx}:${pick.faceDir}:${shift ? 1 : 0}`;
    if (key === lastHover.current) return;
    lastHover.current = key;
    onFaceHover(pick, { shift });
  }

  function setOrbitEnabled(on: boolean) {
    if (controls) controls.enabled = on;
  }

  return (
    <mesh
      geometry={geometry}
      onPointerDown={(e: ThreeEvent<PointerEvent>) => {
        const pick = pickFromEvent(e);
        if (!pick) return;
        e.stopPropagation();
        if (e.altKey && onTimberAction) {
          onTimberAction(0, e.shiftKey ? "rotate" : e.metaKey || e.ctrlKey ? "to-t" : "flip-l");
          return;
        }
        // Tsugite: press face → mark + begin pull; drag along screen Y steps height.
        setOrbitEnabled(false);
        drag.current = { y: e.clientY, armed: true };
        reportHover(pick, e.shiftKey);
        onFaceActivate?.(pick, { shift: e.shiftKey });
        try {
          (e.target as HTMLElement).setPointerCapture?.(e.pointerId);
        } catch {
          /* ignore */
        }
      }}
      onPointerMove={(e: ThreeEvent<PointerEvent>) => {
        if (drag.current?.armed && onFaceNudge) {
          e.stopPropagation();
          const dy = drag.current.y - e.clientY;
          if (Math.abs(dy) < 16) return;
          onFaceNudge(dy > 0 ? 1 : -1);
          drag.current = { y: e.clientY, armed: true };
          return;
        }
        reportHover(pickFromEvent(e), e.shiftKey);
      }}
      onPointerUp={(e: ThreeEvent<PointerEvent>) => {
        if (drag.current?.armed) {
          e.stopPropagation();
          drag.current = null;
          setOrbitEnabled(true);
          try {
            (e.target as HTMLElement).releasePointerCapture?.(e.pointerId);
          } catch {
            /* ignore */
          }
        }
      }}
      onPointerOut={() => {
        if (!drag.current?.armed) reportHover(null, false);
      }}
      onDoubleClick={(e: ThreeEvent<MouseEvent>) => {
        e.stopPropagation();
        const pick = pickFromEvent(e);
        if (pick && onFaceActivate) onFaceActivate(pick, { shift: e.shiftKey });
      }}
    >
      <StudioMaterial
        preset={ROLE_PRESETS.joint}
        color="#ffffff"
        vertexColors
        flatShading
        opacity={1}
      />
    </mesh>
  );
}

function FeedbackOverlayGroup({
  overlays,
  showDiagnostics,
  showContact,
  showFriction,
}: {
  overlays: FeedbackOverlays;
  showDiagnostics: boolean;
  showContact: boolean;
  showFriction: boolean;
}) {
  return (
    <group raycast={() => null}>
      {/* a–f diagnostic overlays (non-interactive — drag targets the joint mesh) */}
      {showDiagnostics && overlays.unconnectedBoxes.map((b, i) => (
        <mesh key={`uc-${i}`} position={b.cell} raycast={() => null}>
          <boxGeometry args={[0.92, 0.92, 0.92]} />
          <meshStandardMaterial color={OVERLAY_COLORS.unconnected} transparent opacity={0.9} />
        </mesh>
      ))}

      {showDiagnostics &&
        overlays.unbridgedParts.map((p, i) =>
          p.cells.map((c, j) => (
            <mesh key={`ub-${i}-${j}`} position={c} raycast={() => null}>
              <boxGeometry args={[0.9, 0.9, 0.9]} />
              <meshStandardMaterial color={p.color} transparent opacity={0.8} />
            </mesh>
          )),
        )}

      {showDiagnostics &&
        overlays.unfabBoxes.map((b, i) => (
          <mesh key={`uf-${i}`} position={b.cell} raycast={() => null}>
            <boxGeometry args={[0.96, 0.96, 0.96]} />
            <meshStandardMaterial color={OVERLAY_COLORS.unfab} transparent opacity={0.8} />
          </mesh>
        ))}

      {showDiagnostics &&
        overlays.checkerLines.map(([a, b], i) => (
          <Line key={`ch-${i}`} points={[a, b]} color={OVERLAY_COLORS.checker} lineWidth={4} />
        ))}

      {showDiagnostics &&
        overlays.slideArrows.map((a, i) => {
          const tooFree = overlays.tooFreeTimbers.includes(a.timber);
          const color = a.color;
          return (
            <group key={`ar-${i}`}>
              <Line points={[a.origin, a.tip]} color={color} lineWidth={tooFree ? 3.2 : 2.2} />
              <mesh position={a.tip} raycast={() => null}>
                <sphereGeometry args={[0.12, 8, 8]} />
                <meshBasicMaterial color={color} />
              </mesh>
              {tooFree && (
                <Line
                  points={outlineSquare(a.origin, a.ax, 0.55)}
                  color={OVERLAY_COLORS.tooFree}
                  lineWidth={2}
                />
              )}
            </group>
          );
        })}

      {showDiagnostics &&
        overlays.weakBoxes.map((b, i) => (
          <mesh key={`wk-${i}`} position={b.cell} raycast={() => null}>
            <boxGeometry args={[1.02, 1.02, 1.02]} />
            <meshStandardMaterial
              color={OVERLAY_COLORS.weak}
              transparent
              opacity={0.72}
              depthWrite={false}
            />
          </mesh>
        ))}
      {showDiagnostics &&
        overlays.weakLines.map(([a, b], i) => (
          <Line key={`wl-${i}`} points={[a, b]} color={OVERLAY_COLORS.weak} lineWidth={2.5} />
        ))}

      {/* g/h — discrete face patterns only (no solid fill; Tsugite contact/friction textures) */}
      {showContact &&
        contactOnlyQuads(overlays, showFriction).map((q, i) => (
          <AreaPattern key={`ct-${i}`} corners={q.corners} pattern="dots" />
        ))}
      {showFriction &&
        overlays.frictionQuads.map((q, i) => (
          <AreaPattern key={`fr-${i}`} corners={q.corners} pattern="triangles" />
        ))}
    </group>
  );
}

/** When both g and h are on, friction faces get triangles; remaining contact faces get dots. */
function contactOnlyQuads(overlays: FeedbackOverlays, showFriction: boolean) {
  if (!showFriction) return overlays.contactQuads;
  const fric = new Set(
    overlays.frictionQuads.map((q) => q.corners.map((c) => c.join(",")).join("|")),
  );
  return overlays.contactQuads.filter(
    (q) => !fric.has(q.corners.map((c) => c.join(",")).join("|")),
  );
}

const AREA_PATTERN_INK = OVERLAY_COLORS.contact;

/** Lift pattern slightly off the face to avoid z-fighting. */
function offsetQuad(
  corners: Array<[number, number, number]>,
  amount = 0.03,
): Array<[number, number, number]> {
  const [a, b, , d] = corners;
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
  nx = (nx / len) * amount;
  ny = (ny / len) * amount;
  nz = (nz / len) * amount;
  return corners.map((c) => [c[0] + nx, c[1] + ny, c[2] + nz] as [number, number, number]);
}

function lerp3(
  p: [number, number, number],
  q: [number, number, number],
  t: number,
): [number, number, number] {
  return [
    p[0] + (q[0] - p[0]) * t,
    p[1] + (q[1] - p[1]) * t,
    p[2] + (q[2] - p[2]) * t,
  ];
}

/**
 * Pattern-only face mark (no tinted quad). Dots = glue/contact, triangles = friction.
 * Marks stay in the face plane and stay sparse so the joint geometry remains readable.
 */
function AreaPattern({
  corners,
  pattern,
}: {
  corners: Array<[number, number, number]>;
  pattern: "dots" | "triangles";
}) {
  const lifted = useMemo(() => offsetQuad(corners, 0.025), [corners]);

  const marks = useMemo(() => {
    const [a, b, c, d] = lifted;
    const uAxis = normalize3(sub3(b, a));
    const vAxis = normalize3(sub3(d, a));
    const out: Array<Array<[number, number, number]>> = [];

    if (pattern === "dots") {
      // 2×2 sparse dots in-plane (Tsugite contact texture, thinned)
      for (const u of [0.32, 0.68]) {
        for (const v of [0.32, 0.68]) {
          const p = lerp3(lerp3(a, b, u), lerp3(d, c, u), v);
          const e = 0.035;
          out.push([add3(p, scale3(uAxis, -e)), add3(p, scale3(uAxis, e))]);
          out.push([add3(p, scale3(vAxis, -e)), add3(p, scale3(vAxis, e))]);
        }
      }
    } else {
      // One small triangle outline per face — discrete friction cue
      const p0 = lerp3(lerp3(a, b, 0.28), lerp3(d, c, 0.28), 0.35);
      const p1 = lerp3(lerp3(a, b, 0.72), lerp3(d, c, 0.72), 0.35);
      const p2 = lerp3(lerp3(a, b, 0.5), lerp3(d, c, 0.5), 0.72);
      out.push([p0, p1], [p1, p2], [p2, p0]);
    }
    return out;
  }, [lifted, pattern]);

  return (
    <group>
      {marks.map((pts, i) => (
        <Line
          key={i}
          points={pts}
          color={AREA_PATTERN_INK}
          lineWidth={1}
          depthTest
          renderOrder={9}
        />
      ))}
    </group>
  );
}

function sub3(p: [number, number, number], q: [number, number, number]): [number, number, number] {
  return [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
}
function add3(p: [number, number, number], q: [number, number, number]): [number, number, number] {
  return [p[0] + q[0], p[1] + q[1], p[2] + q[2]];
}
function scale3(p: [number, number, number], s: number): [number, number, number] {
  return [p[0] * s, p[1] * s, p[2] * s];
}
function normalize3(p: [number, number, number]): [number, number, number] {
  const len = Math.hypot(p[0], p[1], p[2]) || 1;
  return [p[0] / len, p[1] / len, p[2] / len];
}

function outlineSquare(
  center: [number, number, number],
  ax: 0 | 1 | 2,
  s: number,
): Array<[number, number, number]> {
  const pts: Array<[number, number, number]> = [];
  const o: [number, number, number] = [...center];
  const a = ((ax + 1) % 3) as 0 | 1 | 2;
  const b = ((ax + 2) % 3) as 0 | 1 | 2;
  const corners = [
    [-s, -s],
    [s, -s],
    [s, s],
    [-s, s],
    [-s, -s],
  ];
  for (const [u, v] of corners) {
    const p: [number, number, number] = [...o];
    p[a] += u;
    p[b] += v;
    pts.push(p);
  }
  return pts;
}

function SuggestionGhost({ preview }: { preview: SuggestionPreview }) {
  const o = preview.origin;
  return (
    <group>
      {preview.added.map((c, i) => (
        <mesh
          key={`add-${i}`}
          position={[o + c.cell[0] + 0.5, o + c.cell[1] + 0.5, o + c.cell[2] + 0.5]}
        >
          <boxGeometry args={[0.95, 0.95, 0.95]} />
          <meshStandardMaterial
            color="#27ae60"
            wireframe
            transparent
            opacity={0.9}
          />
        </mesh>
      ))}
      {preview.removed.map((c, i) => (
        <mesh
          key={`rm-${i}`}
          position={[o + c.cell[0] + 0.5, o + c.cell[1] + 0.5, o + c.cell[2] + 0.5]}
        >
          <boxGeometry args={[0.95, 0.95, 0.95]} />
          <meshStandardMaterial
            color="#c0392b"
            wireframe
            transparent
            opacity={0.9}
          />
        </mesh>
      ))}
    </group>
  );
}
