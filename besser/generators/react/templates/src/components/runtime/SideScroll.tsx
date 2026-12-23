import React, { useEffect, useRef, useState } from "react";

/** A box that scrolls sideways when its content is wider, and says so: phones and Macs hide the scrollbar. */
export const SideScroll: React.FC<{ className: string; children: React.ReactNode }> = ({ className, children }) => {
  const boxRef = useRef<HTMLDivElement>(null);
  const [wider, setWider] = useState(false);

  useEffect(() => {
    const box = boxRef.current!;
    const observer = new ResizeObserver(() => setWider(box.scrollWidth > box.clientWidth + 1));
    observer.observe(box);
    Array.from(box.children).forEach((child) => observer.observe(child));
    return () => observer.disconnect();
  }, []);

  return (
    <>
      <div ref={boxRef} className={className} tabIndex={wider ? 0 : undefined}>{children}</div>
      {wider && <div className="side-scroll-hint">Scroll sideways to see all columns <span aria-hidden="true">→</span></div>}
    </>
  );
};
