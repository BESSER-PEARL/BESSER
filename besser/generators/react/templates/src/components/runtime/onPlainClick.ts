import type { MouseEvent } from "react";

/** The click handler of a link to a page of this app: `open` shows it without loading the app again. A middle click
    or one with a key held is left to the browser, which opens a new tab or window. */
export const onPlainClick = (open: () => void) => (event: MouseEvent): void => {
  if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  open();
};
