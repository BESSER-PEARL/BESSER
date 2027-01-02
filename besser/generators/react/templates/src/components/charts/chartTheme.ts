// The colours of the theme (its --ds-* variables), each with the look of a design without them.
// The same file in the generated app (BESSER) and in the canvas of the web editor (gui/widgets).
export const TEXT_COLOR = "var(--ds-text, var(--bsr-text, #374151))";
export const AXIS_COLOR = "var(--ds-muted, var(--bsr-muted, #666666))";
export const GRID_COLOR = "var(--ds-border, var(--bsr-border, #e0e0e0))";
export const SURFACE_COLOR = "var(--ds-surface, var(--bsr-surface, #ffffff))";

export const TOOLTIP_THEME = {
  contentStyle: {
    backgroundColor: SURFACE_COLOR,
    borderColor: "var(--ds-border, var(--bsr-border, #cccccc))",
    borderRadius: 6,
    color: TEXT_COLOR,
  },
  itemStyle: { color: TEXT_COLOR },
  // What marks the label the pointer is on
  cursor: { stroke: "var(--ds-border, var(--bsr-border, #cccccc))", fill: "var(--ds-border, var(--bsr-border, #cccccc))", fillOpacity: 0.5 },
  formatter: (value: unknown) =>
    (typeof value === "number" ? value.toLocaleString("en-US", { maximumFractionDigits: 2 }) : String(value ?? "")),
};

// Readable numbers on an axis: large ones in compact form (25B, 1.5M).
export const compactNumber = (value: unknown): string =>
  typeof value === "number" && Math.abs(value) >= 10000
    ? new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 }).format(value)
    : String(value ?? "");

/** Whether the value axis needs steps between whole numbers: not where every value is one, as when records are counted. */
export const hasFractions = (rows: any[], names: string[]): boolean =>
  rows.some((row) => names.some((name) => Number(row[name] ?? 0) % 1 !== 0));
