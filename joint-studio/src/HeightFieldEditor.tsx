export function HeightFieldEditor({
  hf,
  selected,
  highlightFaces,
  onSelect,
}: {
  hf: number[][];
  selected: [number, number] | null;
  highlightFaces: Array<[number, number]>;
  onSelect: (c: [number, number]) => void;
}) {
  if (!hf.length) return null;
  const hi = new Set(highlightFaces.map(([a, b]) => `${a},${b}`));
  return (
    <div
      className="hf-grid"
      style={{ gridTemplateColumns: `repeat(${hf.length}, 28px)` }}
      data-testid="height-field-grid"
    >
      {hf.map((row, i) =>
        row.map((v, j) => (
          <button
            key={`${i}-${j}`}
            type="button"
            className={`hf-cell ${selected && selected[0] === i && selected[1] === j ? "active" : ""} ${
              hi.has(`${i},${j}`) ? "hover-face" : ""
            }`}
            data-testid={`hf-${i}-${j}`}
            onClick={() => onSelect([i, j])}
          >
            {v}
          </button>
        )),
      )}
    </div>
  );
}
