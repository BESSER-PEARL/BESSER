// The labels of a chart: short enough for the room there is, on as many lines as they need.
// The same file in the generated app (BESSER) and in the canvas of the web editor (gui/widgets).
import React from "react";
import { AXIS_COLOR } from "./chartTheme";

export const LABEL_SIZE = 12;
const LINE = 14;

/** About the width of a text at LABEL_SIZE, in the fonts of the themes. */
export const textWidth = (text: string): number =>
  Array.from(text).reduce((width, one) => width + (/[MWmw@%]/.test(one) ? 11 : /[ .,:;'|()iljftr1I]/.test(one) ? 4.5 : /\p{Lu}/u.test(one) ? 8.2 : 7), 0);

const cut = (text: string, width: number): string => {
  if (textWidth(text) <= width) return text;
  let end = text.length - 1;
  while (end > 1 && textWidth(text.slice(0, end)) + 9 > width) end -= 1;
  return `${text.slice(0, end).trimEnd()}…`;
};

/** A label in at most `most` lines of `width` pixels; what has no room there ends in "…". */
export const wrapLabel = (text: string, width: number, most = 2): string[] => {
  const lines: string[] = [];
  text.split(/\s+/).filter(Boolean).forEach((word) => {
    const last = lines[lines.length - 1];
    if (last !== undefined && (lines.length === most || textWidth(`${last} ${word}`) <= width)) {
      lines[lines.length - 1] = `${last} ${word}`;
    } else lines.push(word);
  });
  return lines.map((line) => cut(line, width));
};

const fits = (label: string, width: number, most: number): boolean =>
  !wrapLabel(label, width, most).some((line) => line.endsWith("…"));

interface LabelProps {
  x: number;
  y: number;
  lines: string[];
  anchor?: "start" | "middle" | "end";
  // Where the lines are from (x, y): below it, around it or above it
  place?: "below" | "around" | "above";
  color?: string;
}

export const Label: React.FC<LabelProps> = ({ x, y, lines, anchor = "middle", place = "around", color = AXIS_COLOR }) => {
  const first = place === "below" ? LINE - 3 : place === "above" ? -(lines.length - 1) * LINE - 6 : 4 - ((lines.length - 1) * LINE) / 2;
  return (
    <text x={x} y={y + first} textAnchor={anchor} fontSize={LABEL_SIZE} style={{ fill: color }}>
      {lines.map((line, index) => <tspan key={index} x={x} dy={index ? LINE : 0}>{line}</tspan>)}
    </text>
  );
};

/**
 * The labels under a chart whose places are `band` pixels wide. With `all` every place keeps its label, slanted where
 * they do not fit beside each other (bars); without it some are left out (the points of a line).
 */
export const labelsBelow = (labels: string[], band: number, all: boolean) => {
  const widest = Math.max(0, ...labels.map(textWidth));
  if (all && labels.some((label) => !fits(label, band - 6, 3))) {
    const longest = Math.min(widest, 110);
    return {
      height: Math.round(longest * 0.72) + 18,
      interval: Math.max(0, Math.ceil(LINE / band) - 1),
      tick: ({ x, y, payload }: any) => (
        <text x={x} y={y + 8} textAnchor="end" fontSize={LABEL_SIZE} style={{ fill: AXIS_COLOR }} transform={`rotate(-45 ${x} ${y + 8})`}>
          {cut(String(payload.value), longest)}
        </text>
      ),
    };
  }
  const width = all ? band - 6 : Math.min(widest, 90);
  const lines = Math.max(1, ...labels.map((label) => wrapLabel(label, width, 3).length));
  return {
    height: lines * LINE + 12,
    interval: all ? 0 : Math.max(0, Math.ceil((width + 12) / band) - 1),
    tick: ({ x, y, payload }: any) => <Label x={x} y={y} place="below" lines={wrapLabel(String(payload.value), width, 3)} />,
  };
};

/** The labels beside horizontal bars, in at most 40% of the chart. */
export const labelsBeside = (labels: string[], chartWidth: number) => {
  const width = Math.min(Math.max(0, ...labels.map(textWidth)), chartWidth * 0.4 - 10);
  return {
    width: width + 10,
    interval: 0,
    tick: ({ x, y, payload }: any) => <Label x={x} y={y} anchor="end" lines={wrapLabel(String(payload.value), width)} />,
  };
};

/** The labels around a radar, and the largest radius that leaves room for each of them. */
export const labelsAround = (labels: string[], width: number, height: number) => {
  // Each word on a line of its own where that makes room for the drawing.
  const room = Math.min(width * 0.28, Math.max(60, ...labels.flatMap((label) => label.split(/\s+/)).map(textWidth)));
  const radii = labels.map((label, index) => {
    const sideways = Math.abs(Math.sin((2 * Math.PI * index) / labels.length));
    const wide = Math.max(...wrapLabel(label, room).map(textWidth), 0);
    return sideways < 0.05 ? Infinity : (width / 2 - wide - 4) / sideways - 10;
  });
  return {
    radius: Math.max(20, Math.min(height / 2 - 36, ...radii)),
    tick: ({ x, y, cy, textAnchor, payload }: any) => (
      <Label x={x} y={y} anchor={textAnchor} lines={wrapLabel(String(payload.value), room)}
        place={textAnchor !== "middle" ? "around" : y < cy ? "above" : "below"} />
    ),
  };
};

/** The labels outside of a pie, at the end of a line of 20 pixels, and the largest radius that leaves room for them. */
export const labelsOutside = (names: string[], width: number, height: number, inLegend: boolean) => {
  const widest = Math.max(0, ...names.map(textWidth));
  // Beside the pie there may be no room for the names, which the legend has too.
  const withNames = !inLegend || widest + 100 <= width / 2;
  const nameWidth = Math.min(widest, width * 0.28);
  const linesOf = (name: string, share: string) => [...(withNames ? wrapLabel(name, nameWidth) : []), share];
  const most = Math.max(1, ...names.map((name) => linesOf(name, "").length));
  return {
    linesOf,
    radius: Math.min(height / 2 - 22 - (most * LINE) / 2, width / 2 - (withNames ? Math.max(32, nameWidth) : 32) - 26),
  };
};
