// The colours of a chart: the chosen ones, and for the rest colours that go with the theme and can be told apart.
// The same file in the generated app (BESSER) and in the canvas of the web editor (gui/widgets).

export interface ChartTheme {
  primary: string;
  surface: string;
}

export const DEFAULT_THEME: ChartTheme = { primary: "#2563eb", surface: "#ffffff" };

// Eight hues in four strengths, for charts on a light and on a dark surface.
const ON_LIGHT = [
  "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
  "#0051a1", "#b84a03", "#05846a", "#b57c0f", "#bb517e", "#01580c", "#450eae", "#b2081e",
  "#5d9eef", "#fea37b", "#52a552", "#8577ee", "#ff7b74", "#0365c2", "#d85804", "#009c7d",
  "#d19010", "#d26693", "#006f0f", "#5630c6", "#cf262f", "#024487", "#a14003", "#05745c",
  "#a26f0b", "#aa4270", "#004807", "#390194", "#9a0618",
];
const ON_DARK = [
  "#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263",
  "#81bafe", "#fda580", "#70d0b5", "#f7bf6f", "#fe90b7", "#70d470", "#c3bcfc", "#fea5a1",
  "#0067c2", "#b54804", "#097f66", "#a36d02", "#b82068", "#098219", "#7562c6", "#c13b41",
  "#61a3f2", "#f0885a", "#59ba9f", "#dfa858", "#ec75a1", "#59be5a", "#ada2f6", "#f48583",
];
// Beyond this number no further colour can be told from the others.
const MOST_COLORS = 24;

type Triple = [number, number, number];

/** The linear red, green and blue of `#rgb`, `#rrggbb` or `rgb(r, g, b)`; undefined for other notations. */
const channels = (color: string): Triple | undefined => {
  const digits = /^#([0-9a-f]{6}|[0-9a-f]{3})/i.exec(color.trim())?.[1];
  const values = color.trim().startsWith("#")
    ? (digits?.length === 3 ? Array.from(digits).map((one) => one + one) : digits?.match(/../g))?.map((one) => parseInt(one, 16))
    : /^rgba?\(/.test(color.trim()) ? color.match(/[\d.]+/g)?.slice(0, 3).map(Number) : undefined;
  if (values?.length !== 3) return undefined;
  return values.map((value) => (value <= 10.3 ? value / 255 / 12.92 : ((value / 255 + 0.055) / 1.055) ** 2.4)) as Triple;
};

const times = (matrix: number[][], [r, g, b]: Triple): Triple =>
  matrix.map(([x, y, z]) => Math.min(1, Math.max(0, x * r + y * g + z * b))) as Triple;

/** OKLab: a distance in it is a difference people see. */
const lab = ([r, g, b]: Triple): Triple => {
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
};

// What people without red or green cones see (Machado, Oliveira and Fernandes, 2009).
const NO_RED = [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]];
const NO_GREEN = [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.01182, 0.04294, 0.968881]];

const seen = new Map<string, Triple[]>();
const looksOf = (color: string): Triple[] => {
  if (!seen.has(color)) {
    const rgb = channels(color);
    seen.set(color, rgb ? [lab(rgb), lab(times(NO_RED, rgb)), lab(times(NO_GREEN, rgb))] : []);
  }
  return seen.get(color)!;
};

/** How well two colours can be told apart: from 1 on easily, also by people who are colour-blind. */
export const difference = (a: string, b: string): number => {
  const [other, enough] = [looksOf(b), [0.15, 0.08, 0.08]];
  return Math.min(Infinity, ...looksOf(a).flatMap((look, index) =>
    (other[index] ? [Math.hypot(...look.map((value, axis) => value - other[index][axis])) / enough[index]] : [])));
};

const lightness = (color: string): number => looksOf(color)[0]?.[0] ?? 1;

/** White or black, whichever can be read on a colour. */
export const inkOn = (color: string): string => (lightness(color) < 0.62 ? "#ffffff" : "#0f172a");

/**
 * `count` colours. A chosen colour keeps its place; the first free place gets the main colour of the theme, and each
 * further one the colour that differs most from all others, above all from its neighbours (in a pie the last slice
 * touches the first).
 */
export const chartColors = (count: number, chosen: (string | undefined)[], { primary, surface }: ChartTheme): string[] => {
  const colors: (string | undefined)[] = Array.from({ length: count }, (_, index) => chosen[index] || undefined);
  const candidates = lightness(surface) < 0.5 ? ON_DARK : ON_LIGHT;
  let first = true;
  for (let place = 0; place < count; place++) {
    if (colors[place]) continue;
    if (place >= MOST_COLORS) {
      colors[place] = colors[place - MOST_COLORS];
      continue;
    }
    const distance = (candidate: string) => Math.min(Infinity, ...colors.map((other, index) => {
      if (!other) return Infinity;
      return difference(candidate, other) * (index === 0 || Math.abs(index - place) === 1 ? 0.75 : 1);
    }));
    const followsTheme = first && distance(primary) >= 0.75;
    first = false;
    colors[place] = followsTheme ? primary : candidates.reduce((best, one) => (distance(one) > distance(best) ? one : best));
  }
  return colors as string[];
};
