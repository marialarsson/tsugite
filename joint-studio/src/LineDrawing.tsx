import { Line } from "@react-three/drei";
import { DRAWING_COLORS, type LineGeometry } from "@joint-studio/core";

/** Tsugite-style outlines, end hatch, open dashed links, and tip arrows. */
export function LineDrawing({
  lines,
  /** When feedback overlays draw slide arrows, skip structural tip arrows to avoid double cues. */
  showOrientationArrows = true,
}: {
  lines: LineGeometry;
  showOrientationArrows?: boolean;
}) {
  const outlinePts = toPairs(lines.outlines);
  const hatchPts = toPairs(lines.endHatch);
  const openPts = toPairs(lines.openConnectors);

  return (
    <group>
      {outlinePts.map((pts, i) => (
        <Line key={`ol-${i}`} points={pts} color={DRAWING_COLORS.outline} lineWidth={2.2} />
      ))}
      {hatchPts.map((pts, i) => (
        <Line key={`ht-${i}`} points={pts} color={DRAWING_COLORS.hatch} lineWidth={1} />
      ))}
      {openPts.map((pts, i) => (
        <Line
          key={`op-${i}`}
          points={pts}
          color={DRAWING_COLORS.openDash}
          lineWidth={1.5}
          dashed
          dashSize={0.35}
          gapSize={0.22}
        />
      ))}
      {showOrientationArrows &&
        lines.arrows.map((a: LineGeometry["arrows"][number]) => (
          <OrientationArrow key={`ar-${a.timber}`} arrow={a} />
        ))}
    </group>
  );
}

function OrientationArrow({
  arrow,
}: {
  arrow: LineGeometry["arrows"][number];
}) {
  const color = arrow.alert ? DRAWING_COLORS.arrowAlert : DRAWING_COLORS.arrowOk;
  const dir = sub(arrow.tip, arrow.base);
  const len = Math.hypot(dir[0], dir[1], dir[2]) || 1;
  const nd = scale(dir, 1 / len);
  const headLen = Math.min(0.5, len * 0.32);
  const headHalf = headLen * 0.45;
  const shaftTip = add(arrow.tip, scale(nd, -headLen));
  const up: [number, number, number] = Math.abs(nd[1]) < 0.85 ? [0, 1, 0] : [1, 0, 0];
  const side = norm(cross(nd, up));
  const left = add(shaftTip, add(scale(side, headHalf), scale(nd, -headLen * 0.05)));
  const right = add(shaftTip, add(scale(side, -headHalf), scale(nd, -headLen * 0.05)));

  return (
    <group>
      <Line points={[arrow.base, arrow.tip]} color={color} lineWidth={2.2} />
      <Line points={[left, arrow.tip, right]} color={color} lineWidth={2} />
    </group>
  );
}

function toPairs(flat: Float32Array): Array<Array<[number, number, number]>> {
  const out: Array<Array<[number, number, number]>> = [];
  for (let i = 0; i + 5 < flat.length; i += 6) {
    out.push([
      [flat[i], flat[i + 1], flat[i + 2]],
      [flat[i + 3], flat[i + 4], flat[i + 5]],
    ]);
  }
  return out;
}

function sub(a: [number, number, number], b: [number, number, number]): [number, number, number] {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}
function add(a: [number, number, number], b: [number, number, number]): [number, number, number] {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}
function scale(a: [number, number, number], s: number): [number, number, number] {
  return [a[0] * s, a[1] * s, a[2] * s];
}
function cross(a: [number, number, number], b: [number, number, number]): [number, number, number] {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function norm(v: [number, number, number]): [number, number, number] {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
}
