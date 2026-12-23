// The same file in the generated app (BESSER) and in the canvas of the web editor (gui/widgets).
import React, { CSSProperties, useLayoutEffect, useRef, useState } from "react";
import { ChartTheme, DEFAULT_THEME } from "./chartColors";
import { TEXT_COLOR } from "./chartTheme";

/** The box of a plot: its width in pixels (0 before it is known) and the colours of the theme there. */
export const useChartBox = () => {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const [theme, setTheme] = useState<ChartTheme>(DEFAULT_THEME);

  // With every drawing: in the editor the theme can change under a chart.
  useLayoutEffect(() => {
    if (!ref.current) return;
    const style = getComputedStyle(ref.current);
    const primary = style.getPropertyValue("--ds-primary").trim() || DEFAULT_THEME.primary;
    const surface = ["--ds-surface", "--bsr-surface"].map((name) => style.getPropertyValue(name).trim()).find(Boolean)
      || DEFAULT_THEME.surface;
    if (primary !== theme.primary || surface !== theme.surface) setTheme({ primary, surface });
  });

  useLayoutEffect(() => {
    const box = ref.current;
    if (!box) return undefined;
    const measure = () => setWidth(Math.floor(box.getBoundingClientRect().width));
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(box);
    return () => observer.disconnect();
  }, []);

  return { ref, width, theme };
};

export type PlotRef = ReturnType<typeof useChartBox>["ref"];

export interface LegendEntry {
  key: string;
  text: string;
  color: string;
}

interface Props {
  id?: string;
  title?: string;
  legend: LegendEntry[];
  legendPosition?: string;
  // The entries that are switched off, and what a click on one does; without it the legend is plain text
  hidden?: Set<string>;
  onToggle?: (key: string) => void;
  plotRef: PlotRef;
  height: number;
  styles?: CSSProperties;
  className?: string;
  // The plot, and what stands below it
  plot: React.ReactNode;
  children?: React.ReactNode;
}

/** What all charts have around their plot. The legend is outside of it, so that it never covers the drawing. */
export const ChartFrame: React.FC<Props> = ({
  id, title, legend, legendPosition = "top", hidden, onToggle, plotRef, height, styles, className, plot, children,
}) => {
  const beside = legendPosition === "left" || legendPosition === "right";
  const legendFirst = legendPosition === "top" || legendPosition === "left";
  const entries = legend.map(({ key, text, color }) => {
    const off = hidden?.has(key);
    return (
      <span
        key={key}
        role={onToggle && "button"}
        tabIndex={onToggle && 0}
        aria-pressed={onToggle && !off}
        onClick={onToggle && (() => onToggle(key))}
        onKeyDown={onToggle && ((event) => {
          if (event.key !== "Enter" && event.key !== " ") return;
          event.preventDefault();
          onToggle(key);
        })}
        style={{
          display: "inline-flex", alignItems: "center", gap: "6px", cursor: onToggle && "pointer",
          ...(onToggle && { minWidth: "var(--bsr-tap, auto)", minHeight: "var(--bsr-tap, auto)" }),
          opacity: off ? 0.4 : 1, textDecoration: off ? "line-through" : "none",
        }}
      >
        <span style={{ width: 12, height: 12, flexShrink: 0, backgroundColor: color, borderRadius: 2 }} />
        {text}
      </span>
    );
  });
  const legendBox = entries.length > 0 && (
    <div
      style={{
        display: "flex", flexDirection: beside ? "column" : "row", flexWrap: beside ? "nowrap" : "wrap", justifyContent: "center",
        gap: "6px 14px", padding: "4px 8px 12px", fontSize: 13, lineHeight: 1.4, color: TEXT_COLOR,
      }}
    >
      {entries}
    </div>
  );
  return (
    <div id={id} className={className ? `bsr-runtime ${className}` : "bsr-runtime"} style={{ width: "100%", minHeight: "400px", color: TEXT_COLOR, ...styles }}>
      <div style={{ paddingBottom: "20px" }}>
        {title && (
          <h3 style={{ textAlign: "center", margin: "0 0 10px", fontSize: "1.17em", lineHeight: 1.5, fontWeight: "bold" }}>{title}</h3>
        )}
        <div style={{ display: beside ? "flex" : "block", alignItems: "center" }}>
          {legendFirst && legendBox}
          <div ref={plotRef} style={{ flex: 1, minWidth: 0, height }}>{plot}</div>
          {!legendFirst && legendBox}
        </div>
        {children}
      </div>
    </div>
  );
};
