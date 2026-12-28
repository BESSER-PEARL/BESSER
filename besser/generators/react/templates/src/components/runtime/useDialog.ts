import { useEffect, useRef } from "react";

const CONTROLS = ["input:not([tabindex='-1'])", "select", "textarea", "button:not([disabled])"];

/** Tab goes round inside the dialog, not through the page it covers. */
export const keepTabInside = (event: KeyboardEvent, dialog: HTMLElement) => {
  const stops = Array.from(dialog.querySelectorAll<HTMLElement>(CONTROLS.join(", ")));
  const first = event.shiftKey ? stops[stops.length - 1] : stops[0];
  const last = event.shiftKey ? stops[0] : stops[stops.length - 1];
  if (document.activeElement === last || !dialog.contains(document.activeElement)) {
    event.preventDefault();
    first?.focus();
  }
};

/** The keyboard in a dialog, for the element that gets the ref: the first field of its form takes the focus and what
    opened the dialog gets it back, Tab stays inside, and Escape calls `onEscape`. */
export const useDialog = (open: boolean, onEscape: () => void) => {
  const dialogRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onEscape();
      else if (event.key === "Tab" && dialogRef.current) keepTabInside(event, dialogRef.current);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  useEffect(() => {
    if (!open) return;
    const opener = document.activeElement as HTMLElement | null;
    const dialog = dialogRef.current;
    (dialog?.querySelector<HTMLElement>(CONTROLS.map((control) => `form ${control}`).join(", "))
      ?? dialog?.querySelector<HTMLElement>("button"))?.focus();
    return () => opener?.focus();
  }, [open]);

  return dialogRef;
};
