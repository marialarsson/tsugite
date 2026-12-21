import type { ReactNode } from "react";
import { createPortal } from "react-dom";

/**
 * Render modal chrome on document.body so overflow:auto panels (kitchen
 * inspector, gallery sidebars) cannot clip position:fixed backdrops.
 */
export function ModalPortal({ children }: { children: ReactNode }) {
  if (typeof document === "undefined") return null;
  return createPortal(children, document.body);
}
