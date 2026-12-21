import type { HostSession } from "@joint-studio/core";
import { useState } from "react";
import { t } from "./i18n";

/** Local hand-cut video for a catalog joint — play only; no record, robot, or upload. */
export function JointVideoPlay({
  host,
  jointTypeId,
}: {
  host: HostSession;
  jointTypeId: string;
}) {
  const videoPath = host.getJointVideo(jointTypeId);
  const [playing, setPlaying] = useState(false);

  if (!videoPath) return null;

  const src = videoPath.startsWith("file:") ? videoPath : `file://${videoPath}`;

  return (
    <div className="joinery-joint-video" aria-label={t("Hand-cut video")}>
      <p className="sub">{t("Local video of cutting this joint by hand. No robot, no CNC, no upload.")}</p>
      <button
        type="button"
        className="primary"
        data-testid="joint-video-play"
        aria-label={t("Play video")}
        onClick={() => setPlaying(true)}
      >
        {t("Play video")}
      </button>
      {playing ? (
        <video
          src={src}
          controls
          autoPlay
          playsInline
          style={{ display: "block", width: "100%", maxHeight: "240px", marginTop: "0.5rem" }}
        />
      ) : null}
    </div>
  );
}
