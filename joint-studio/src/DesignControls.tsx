import {
  HostSession,
  TIMBER_DIM_MM_MAX,
  TIMBER_DIM_MM_MIN,
  type JointParams,
} from "@joint-studio/core";
import { SteppedNumberField } from "./SteppedNumberField";
import { t } from "./i18n";

export function DesignControls({
  params,
  onChange,
}: {
  params: JointParams;
  onChange: (fn: (host: HostSession) => void) => void;
}) {
  return (
    <>
      <div className="row">
        <label className="field grow">{t("Sliding axis")}<select
            data-testid="sliding-axis"
            value={params.slidingAxis}
            onChange={(e) => onChange((h) => h.setSlidingAxis(Number(e.target.value) as 0 | 1 | 2))}
          >
            <option value={0}>{t("X")}</option>
            <option value={1}>{t("Y")}</option>
            <option value={2}>{t("Z")}</option>
          </select>
        </label>
        <SteppedNumberField
          label={t("Timbers")}
          testId="timber-count"
          value={params.timberCount}
          min={2}
          max={6}
          title={t("Number of timbers (2–6). Gallery recommendations are densest at 2–4.")}
          onValue={(n) => onChange((h) => h.setTimberCount(n))}
        />
        <SteppedNumberField
          label={t("Res")}
          testId="resolution"
          value={params.resolution}
          min={2}
          max={5}
          onValue={(n) => onChange((h) => h.setResolution(n))}
        />
      </div>
      <div className="row">
        <SteppedNumberField
          className="grow"
          label={t("Angle")}
          testId="angle"
          value={params.angleDeg}
          min={-80}
          max={80}
          onValue={(n) => onChange((h) => h.setAngle(n))}
        />
        <SteppedNumberField
          label={t("Dim mm")}
          testId="dim-x"
          value={params.timberDimsMm[0]}
          min={TIMBER_DIM_MM_MIN}
          max={TIMBER_DIM_MM_MAX}
          onValue={(n) => onChange((h) => h.setTimberDims([n, n, n], true))}
        />
      </div>
      <div className="row">
        <button type="button" data-testid="timber-to-t" onClick={() => onChange((h) => { h.moveTimber(0, "to-t"); })}>{t("T-01 → T")}</button>
        <button type="button" data-testid="timber-flip" onClick={() => onChange((h) => { h.moveTimber(0, "flip-l"); })}>{t("Flip T-01")}</button>
        <button
          type="button"
          data-testid="timber-rotate"
          onClick={() => onChange((h) => { h.rotateTimber(0, ((params.fixedSides[0][0].ax + 1) % 3) as 0 | 1 | 2, true); })}
        >{t("Rotate T-01")}</button>
      </div>
    </>
  );
}
