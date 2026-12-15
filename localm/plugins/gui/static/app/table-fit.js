// SPDX-License-Identifier: AGPL-3.0-or-later
// Fits a .data-table to the width of its wrapper. The wrapper carries the full
// row when the table fits, else `fit-compact` (columns marked .opt-cell hidden),
// else `fit-stacked` (one card per record). The wrapper
// never scrolls sideways. Re-fits on the animation frame after the wrapper's
// width or content changes, at most once per frame. The re-fit never runs inside
// the ResizeObserver callback. See test "fitTable never re-fits inside the
// ResizeObserver callback".

export const FIT_MODES = ["full", "fit-compact", "fit-stacked"];

const observed = new WeakSet();

/**
 * Returns the first of "full" and "fit-compact" for which `fits(mode)` is
 * true, else "fit-stacked".
 * @param {(mode: string) => boolean} fits
 * @returns {"full" | "fit-compact" | "fit-stacked"}
 */
export function fitMode(fits) {
  if (fits("full")) return "full";
  if (fits("fit-compact")) return "fit-compact";
  return "fit-stacked";
}

function applyMode(wrapper, mode) {
  wrapper.classList.toggle("fit-compact", mode === "fit-compact");
  wrapper.classList.toggle("fit-stacked", mode === "fit-stacked");
}

function refit(wrapper) {
  const mode = fitMode((m) => {
    applyMode(wrapper, m);
    return wrapper.scrollWidth <= wrapper.clientWidth + 1;
  });
  applyMode(wrapper, mode);
}

/**
 * Fits the table inside `wrapper` now and on every later change of the
 * wrapper's width or content. Safe to call after each re-render; the wrapper
 * is observed once. A null wrapper is ignored.
 * @param {HTMLElement | null} wrapper
 */
export function fitTable(wrapper) {
  if (!wrapper) return;
  wrapper.classList.add("table-fit");
  refit(wrapper);
  if (observed.has(wrapper) || typeof ResizeObserver !== "function") return;
  observed.add(wrapper);
  const nextFrame = globalThis.requestAnimationFrame || ((cb) => setTimeout(cb, 16));
  let pending = false;
  const refitNextFrame = () => {
    if (pending) return;
    pending = true;
    nextFrame(() => { pending = false; refit(wrapper); });
  };
  let lastWidth = wrapper.clientWidth;
  new ResizeObserver(() => {
    const width = wrapper.clientWidth;
    if (width === lastWidth) return;
    lastWidth = width;
    refitNextFrame();
  }).observe(wrapper);
  if (typeof MutationObserver !== "function") return;
  new MutationObserver(refitNextFrame)
    .observe(wrapper, { childList: true, subtree: true, characterData: true });
}
