/** Stop Escape leaving the window full screen. Each studio still handles the same key. */
export function holdFullscreenOnEscape(): void {
  window.addEventListener(
    "keydown",
    (event) => {
      if (event.key === "Escape") event.preventDefault();
    },
    true,
  );
}
