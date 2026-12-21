export interface GalleryAgentProgress {
  phase: "sending" | "waiting" | "polling" | "evaluating" | "saving" | "done" | "error";
  message: string;
  /** True when the user should expect a longer wait (Cursor cloud agents). */
  slow?: boolean;
}

export type GalleryAgentProgressListener = (progress: GalleryAgentProgress) => void;
