import { useEffect, useRef, useState } from "react";

/**
 * A number the person can finish typing.
 * A half-finished value stays on screen until Enter or leaving the field.
 * Lengths are millimetres. The spinner still applies one step at a time.
 */
export function MillimetreField({
  testId,
  value,
  minimum = 0,
  maximum,
  step = 1,
  unset = false,
  locked = false,
  onCommit,
}: {
  testId: string;
  value: number;
  minimum?: number;
  maximum?: number;
  step?: number;
  /** Empty until a number is typed. Used when the selection does not share one measurement. */
  unset?: boolean;
  /** Laser lock — refuse typing until unlockMeasure clears it. */
  locked?: boolean;
  onCommit: (mm: number) => void;
}) {
  const [text, setText] = useState(() => (unset ? "" : format(value, step)));
  const focused = useRef(false);

  useEffect(() => {
    if (!focused.current) setText(unset ? "" : format(value, step));
  }, [value, step, unset]);

  function commit(raw = text) {
    if (locked) {
      setText(unset ? "" : format(value, step));
      return;
    }
    if (unset && raw.trim() === "") {
      setText("");
      return;
    }
    const parsed = Number(raw);
    const next = Number.isFinite(parsed) ? snap(parsed, step) : Number.NaN;
    if (!Number.isFinite(next) || next < minimum || (maximum !== undefined && next > maximum)) {
      setText(format(value, step));
      return;
    }
    setText(format(next, step));
    if (next !== value) onCommit(next);
  }

  return (
    <input
      data-testid={testId}
      className="mm-field"
      type="number"
      inputMode={step < 1 ? "decimal" : "numeric"}
      step={step}
      value={text}
      readOnly={locked}
      aria-readonly={locked || undefined}
      onFocus={() => {
        focused.current = true;
      }}
      onChange={(event) => {
        if (locked) return;
        const next = event.target.value;
        setText(next);
        const parsed = Number(next);
        if (Number.isFinite(parsed) && oneStep(parsed, value, step)) commit(next);
      }}
      onBlur={() => {
        focused.current = false;
        commit();
      }}
      onKeyDown={(event) => {
        if (event.key === "Enter") {
          event.preventDefault();
          commit();
        }
      }}
    />
  );
}

function oneStep(parsed: number, value: number, step: number): boolean {
  return Math.abs(Math.abs(parsed - value) - step) <= Math.max(1e-6, Math.abs(step) * 1e-6);
}

function snap(n: number, step: number): number {
  if (step >= 1) return Math.round(n);
  const places = decimalPlaces(step);
  const factor = 10 ** places;
  return Math.round(n * factor) / factor;
}

function format(n: number, step: number): string {
  if (step >= 1) return String(Math.round(n));
  return String(snap(n, step));
}

function decimalPlaces(step: number): number {
  const text = String(step);
  const dot = text.indexOf(".");
  return dot === -1 ? 0 : text.length - dot - 1;
}
