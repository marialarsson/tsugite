import { useEffect, useRef, useState } from "react";
import { t } from "./i18n";

/**
 * Number field with explicit − / + controls.
 * Native `type="number"` spinners double-step with controlled React values in
 * some browsers; custom buttons apply exactly one step per click.
 */
export function SteppedNumberField({
  label,
  value,
  min,
  max,
  step = 1,
  testId,
  title,
  className,
  onValue,
}: {
  label: string;
  value: number;
  min?: number;
  max?: number;
  step?: number;
  testId: string;
  title?: string;
  className?: string;
  onValue: (n: number) => void;
}) {
  const [draft, setDraft] = useState(String(value));
  const focused = useRef(false);
  useEffect(() => {
    if (!focused.current) setDraft(String(value));
  }, [value]);

  const clamp = (n: number) => {
    let next = n;
    if (min !== undefined) next = Math.max(min, next);
    if (max !== undefined) next = Math.min(max, next);
    return next;
  };

  const commit = (n: number) => {
    if (!Number.isFinite(n)) {
      setDraft(String(value));
      return;
    }
    const next = clamp(n);
    setDraft(String(next));
    if (next !== value) onValue(next);
  };

  const atMin = min !== undefined && value <= min;
  const atMax = max !== undefined && value >= max;

  return (
    <label className={`field ${className ?? ""}`.trim()} title={t(title)}>
      {t(label)}
      <div className="stepped-number">
        <button
          type="button"
          className="stepped-number-btn"
          data-testid={`${testId}-down`}
          aria-label={t("Decrease {label}", { label })}
          disabled={atMin}
          onClick={() => commit(value - step)}
        >
          −
        </button>
        <input
          data-testid={testId}
          className="stepped-number-input"
          type="text"
          inputMode="numeric"
          value={draft}
          onFocus={() => {
            focused.current = true;
          }}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={() => {
            focused.current = false;
            commit(Number(draft));
          }}
          onKeyDown={(e) => {
            if (e.key === "ArrowUp") {
              e.preventDefault();
              commit(value + step);
            } else if (e.key === "ArrowDown") {
              e.preventDefault();
              commit(value - step);
            } else if (e.key === "Enter") {
              e.preventDefault();
              commit(Number(draft));
            }
          }}
        />
        <button
          type="button"
          className="stepped-number-btn"
          data-testid={`${testId}-up`}
          aria-label={t("Increase {label}", { label })}
          disabled={atMax}
          onClick={() => commit(value + step)}
        >
          +
        </button>
      </div>
    </label>
  );
}
