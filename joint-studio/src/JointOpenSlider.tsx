import { t } from "./i18n";

/** Percent shown on the joint-opening slider, from seated (0) to fully apart (100). */
export function jointOpenPercent(ratio: number): number {
  const clamped = Math.min(1, Math.max(0, ratio));
  return Math.round(clamped * 100);
}

function jointOpenReadout(percent: number): string {
  if (percent <= 0) return t("Closed");
  if (percent >= 100) return t("Fully open");
  return t("Joint {percent}% open", { percent });
}

/**
 * Slider that seats a joint or pulls its pieces apart a little at a time.
 * The host owns the fraction; this control only reports it.
 */
export function JointOpenSlider({
  ratio,
  onChange,
}: {
  ratio: number;
  onChange: (ratio: number) => void;
}) {
  const percent = jointOpenPercent(ratio);
  const readout = jointOpenReadout(percent);
  return (
    <label className="joint-open-slider">
      <span className="joint-open-slider-row">
        <span>{t("Open the joint")}</span>
        <span className="joint-open-readout" data-testid="joint-open-readout">
          {readout}
        </span>
      </span>
      <input
        type="range"
        min={0}
        max={100}
        step={1}
        value={percent}
        data-testid="joint-open-slider"
        aria-label={t("Open the joint")}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent}
        aria-valuetext={readout}
        onChange={(event) => onChange(Number(event.target.value) / 100)}
      />
    </label>
  );
}
