// While the device is dark, the app takes the dark colours of src/index.css, and what the design colours itself keeps
// its colours. A design is made in the light, so its text has to stay readable where the two meet:
//  - an element with a light background or a picture of its own keeps the light look, with all that lies on it
//    (data-surface); when the whole page lies on it, so does what is around the page: the footer, and what a wide part
//    uncovers. Where the dark page would show through a picture or a see-through background, it gets the colour it has
//    in the light (data-paper). Not when a text on it is light: that reads better the darker it is beneath;
//  - a text too dark for the dark page or card it lies on is lightened, no more than it needs (data-lightened).
// index.css reads the marks. The runtime components choose their colours themselves, but what a hand-written column of
// src/extensions.tsx shows in a table (.bsr-extension) is part of the design.

type Rgba = [number, number, number, number];

/** WCAG relative luminance: 0 is black, 1 is white. */
export const luminance = ([red, green, blue]: number[]): number => {
  const [r, g, b] = [red, green, blue].map((value) => {
    const part = value / 255;
    return part <= 0.04045 ? part / 12.92 : ((part + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
};

/** WCAG contrast of two luminances: 1 (the same) to 21. */
export const contrast = (a: number, b: number): number => (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);

// Black text reads better than white text on a background above this luminance.
const LIGHT_BACKGROUND = 0.179;
// WCAG AA for text.
const READABLE = 4.5;
const LIGHTER_STEP = 0.05;
const WHITE: Rgba = [255, 255, 255, 1];
// Dark colours of index.css a text of the design can lie on.
const SELECTED = "--bsr-selected";
const DARK_BACKGROUNDS = ["--bsr-page", "--bsr-surface", "--bsr-raised", SELECTED];
const EXTENSION = ".bsr-extension";

const dark = window.matchMedia("(prefers-color-scheme: dark)");
const pixel = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
const parsed = new Map<string, Rgba>();

/** A CSS colour in any notation (rgb, oklch, a name) as red, green, blue (0-255) and alpha (0-1). */
const toRgba = (color: string): Rgba => {
  let rgba = parsed.get(color);
  if (!rgba && pixel) {
    pixel.clearRect(0, 0, 1, 1);
    pixel.fillStyle = color;
    pixel.fillRect(0, 0, 1, 1);
    const [r, g, b, a] = Array.from(pixel.getImageData(0, 0, 1, 1).data);
    rgba = [r, g, b, a / 255];
    parsed.set(color, rgba);
  }
  return rgba ?? [0, 0, 0, 0];
};

/** The background of an element: its colour, or the first one of its gradient. */
const backgroundOf = (style: CSSStyleDeclaration): Rgba => {
  const gradient = /gradient\(.*?(\w+\([^()]*\))/.exec(style.backgroundImage);
  return toRgba(gradient ? gradient[1] : style.backgroundColor);
};

/** A colour laid over an opaque one. */
const over = (top: Rgba, bottom: Rgba): Rgba => {
  const [r, g, b] = [0, 1, 2].map((i) => top[i] * top[3] + bottom[i] * (1 - top[3]));
  return [r, g, b, 1];
};

/** What is seen of `layers`, the first on top, on an opaque `ground`. */
const allOver = (layers: Rgba[], ground: Rgba): Rgba => layers.reduceRight((below, layer) => over(layer, below), ground);

const toCss = (color: Rgba): string => `rgb(${color.slice(0, 3).join(", ")})`;

/** The backgrounds a text of `element` lies on, from its own to the first opaque one. The row of a table changes its
 *  colour when it is touched or selected: `selected`, the lightest, stands for all of them. */
const layersUnder = (element: HTMLElement, selected: Rgba): Rgba[] => {
  const layers: Rgba[] = [];
  for (let node: HTMLElement | null = element; node; node = node.parentElement) {
    layers.push(node.matches(".bsr-runtime tr") ? selected : backgroundOf(getComputedStyle(node)));
    if (layers[layers.length - 1][3] === 1) break;
  }
  return layers;
};

// A field shows its value, and a runtime component's title inherits the text colour of the design around it.
const showsText = (element: HTMLElement): boolean =>
  element.matches("input, select, textarea, .bsr-runtime") ||
  Array.from(element.childNodes).some((node) => node.nodeType === Node.TEXT_NODE && node.textContent!.trim() !== "");

/** Whether a text of the design, of `element` or in it with no other background between, is lighter than `background`. */
const hasLighterText = (element: HTMLElement, background: Rgba, pageText: string): boolean => {
  const { color } = getComputedStyle(element);
  if (showsText(element) && color !== pageText && luminance(toRgba(color)) > luminance(background)) return true;
  return !element.matches(".bsr-runtime") && Array.from(element.children as HTMLCollectionOf<HTMLElement>).some((child) =>
    backgroundOf(getComputedStyle(child))[3] === 0 && hasLighterText(child, background, pageText));
};

/** `color` mixed with white until it reads on a dark `background` as well as it does on white. */
const lighten = (color: Rgba, background: Rgba): string => {
  const wanted = Math.max(READABLE, contrast(luminance(color), 1));
  for (let white = LIGHTER_STEP; white < 1; white += LIGHTER_STEP) {
    const lighter = color.slice(0, 3).map((value) => Math.round(value + (255 - value) * white));
    if (contrast(luminance(lighter), luminance(background)) >= wanted) return `rgb(${lighter.join(", ")})`;
  }
  return "rgb(255, 255, 255)";
};

/** A colour that is fading would be read as one it only passes through. */
const finishFades = (): void =>
  document.getAnimations().forEach((animation) => {
    if (animation instanceof CSSTransition && animation.transitionProperty.includes("color")) animation.finish();
  });

/** Whether a whole page lies on `element`: nothing is beside it, and it is as wide as the page. */
const holdsThePage = (element: HTMLElement): boolean => {
  const main = document.querySelector<HTMLElement>(".app-main");
  let node: HTMLElement | null = element;
  while (node && node !== main && node.parentElement?.childElementCount === 1) node = node.parentElement;
  return node !== null && node === main && element.offsetWidth >= main.clientWidth;
};

const markDesign = (): void => {
  document.querySelectorAll<HTMLElement>("[data-surface], [data-paper], [data-lightened]").forEach((element) => {
    ["data-surface", "data-paper", "data-lightened"].forEach((mark) => element.removeAttribute(mark));
    ["--design-text", "--design-paper"].forEach((colour) => element.style.removeProperty(colour));
  });
  if (!dark.matches) return;
  finishFades();
  const body = getComputedStyle(document.body);
  const pageText = body.color;
  const colourOf = (role: string): Rgba => toRgba(body.getPropertyValue(role).trim());
  const darkBackgrounds = DARK_BACKGROUNDS.map((role) => colourOf(role).join());
  const onDark = (layers: Rgba[]): boolean => darkBackgrounds.includes(layers[layers.length - 1].join());
  const selected = colourOf(SELECTED);
  const design = document.querySelectorAll<HTMLElement>(`.app-container *:not(.bsr-runtime *), ${EXTENSION} *`);
  let surface: HTMLElement | null = null;
  let surfaceOnPaper = false;
  let marks: Array<[HTMLElement, "surface" | "paper" | "lightened", string]> = [];
  for (const element of [document.body, ...Array.from(design)]) {
    const inLight = surface?.contains(element) ?? false;
    if (inLight && !surfaceOnPaper) continue; // light with it
    const style = getComputedStyle(element);
    const own = backgroundOf(style);
    const picture = style.backgroundImage.includes("url(");
    const painted = picture || own[3] > 0;
    if (!painted && (inLight || !showsText(element))) continue; // nothing of it is seen
    const layers = layersUnder(element, selected);
    const page = layers[layers.length - 1];
    const background = allOver(layers.slice(0, -1), page);
    const colour = toRgba(style.backgroundColor);
    const seeThrough = painted && colour[3] < 1 && onDark(layers);
    const between = layers.slice(1, -1);
    const paper = allOver([colour, ...between], WHITE); // its colour in the light
    const lightText = seeThrough && hasLighterText(element, picture ? paper : allOver([own, ...between], WHITE), pageText);
    if (inLight) {
      // The dark page no longer shows through it: it gets the colour it has there.
      if (lightText) marks.push([element, "paper", toCss(allOver([colour, ...between], page))]);
      continue;
    }
    // Light as it is seen, also as a thin white veil, or several, over the dark page; or by its own colour.
    const light = luminance(background) > LIGHT_BACKGROUND
      || (!lightText && own[3] >= 0.5 && luminance(own) > LIGHT_BACKGROUND);
    if (picture || light) {
      if (holdsThePage(element)) {
        marks = [[document.body, "surface", "#000"]];
        break;
      }
      // The light text of the dark page does not read here; a text colour of the design does.
      const text = style.color === pageText ? "#000" : style.color;
      marks.push([element, "surface", text]);
      if (element === document.body) break;
      surface = element;
      surfaceOnPaper = seeThrough && !lightText;
      if (surfaceOnPaper) marks.push([element, "paper", toCss(paper)]);
    } else if (showsText(element)) {
      // On a background of the design's own, the text stays as the design has it.
      if (!onDark(layers)) continue;
      const text = over(toRgba(style.color), background);
      if (contrast(luminance(text), luminance(background)) < READABLE) {
        marks.push([element, "lightened", lighten(text, background)]);
      }
    }
  }
  // Only now that everything is read: a mark changes the colours of what lies in the element.
  marks.forEach(([element, mark, colour]) => {
    element.dataset[mark] = "";
    element.style.setProperty(mark === "paper" ? "--design-paper" : "--design-text", colour);
  });
  finishFades(); // what was unmarked for a moment does not fade back
};

/** Marks the design now, after every change of a page, and when the device's setting changes. */
export const followDeviceTheme = (): void => {
  // What a component changes in itself is no change of the design, but new rows can hold hand-written columns.
  const isDesign = ({ target, type }: MutationRecord): boolean => {
    const element = target as HTMLElement;
    const runtime = element.closest(".bsr-runtime");
    return !runtime || runtime === element || element.closest(EXTENSION) !== null
      || (type === "childList" && element.querySelector(EXTENSION) !== null);
  };
  const observer = new MutationObserver((changes) => {
    if (changes.some(isDesign)) update();
  });
  const update = (): void => {
    markDesign();
    observer.takeRecords(); // what the marks changed is no change of the page
  };
  observer.observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ["class", "style"] });
  dark.addEventListener("change", update);
  update();
};
