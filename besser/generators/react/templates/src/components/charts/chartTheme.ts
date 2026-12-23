// The colours of the theme (its --ds-* variables), each with the look of a design without them.
export const TEXT_COLOR = "var(--ds-text, #374151)";
export const AXIS_COLOR = "var(--ds-muted, #666666)";
export const GRID_COLOR = "var(--ds-border, #e0e0e0)";

export const TOOLTIP_THEME = {
  contentStyle: {
    backgroundColor: "var(--ds-surface, #ffffff)",
    borderColor: "var(--ds-border, #cccccc)",
    color: TEXT_COLOR,
  },
  // What marks the label the pointer is on
  cursor: { stroke: "var(--ds-border, #cccccc)", fill: "var(--ds-border, #cccccc)" },
};
