import React, { useEffect, useRef, useState } from "react";
import "./MenuButton.css";

/** Opens the menu on a phone (MenuButton.css): it stands before the links, in the element that holds them. */
export const MenuButton: React.FC = () => {
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    const self = button.current!;
    const menu = self.parentElement!;
    // The colour that reads on the menu is that of its links
    const link = Array.from(menu.querySelectorAll("a")).find((a) => !a.hasAttribute("aria-current")
      && self.compareDocumentPosition(a) & Node.DOCUMENT_POSITION_FOLLOWING);
    if (link) self.style.color = getComputedStyle(link).color;

    const onClick = (event: MouseEvent) => {
      if ((event.target as Element).closest("a")) setOpen(false);
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || self.getAttribute("aria-expanded") !== "true") return;
      setOpen(false);
      self.focus();
    };
    menu.addEventListener("click", onClick);
    menu.addEventListener("keydown", onKeyDown);
    return () => {
      menu.removeEventListener("click", onClick);
      menu.removeEventListener("keydown", onKeyDown);
    };
  }, []);

  return (
    <button ref={button} type="button" className="bsr-menu-button bsr-runtime" aria-label="Menu" aria-expanded={open}
      onClick={() => setOpen(!open)}>
      <svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden="true">
        <path d={open ? "M6 6l12 12M18 6L6 18" : "M4 7h16M4 12h16M4 17h16"} />
      </svg>
    </button>
  );
};
