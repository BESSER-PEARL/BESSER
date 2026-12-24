import React, { useState } from "react";
import "./LongText.css";

/** A long text in a small place: its first lines, and a button that shows the rest. */
export const LongText: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [open, setOpen] = useState(false);
  return (
    <>
      <div className={open ? undefined : "long-text-cut"}>{children}</div>
      <button type="button" className="long-text-more" aria-expanded={open} onClick={() => setOpen(!open)}>
        {open ? "Show less" : "Show more"}
      </button>
    </>
  );
};
