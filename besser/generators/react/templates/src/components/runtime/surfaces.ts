// While the device is dark, the app takes the dark colours of src/index.css, and what the design colours itself keeps
// its colours. A design is made in the light, so its text has to stay readable where the two meet:
//  - an element with a light background of its own keeps the light look, with all that lies on it (data-surface); when
//    the whole page lies on it, so does what is around the page: the footer, and what a wide part uncovers;
//  - a text too dark for the dark page or card it lies on is lightened, no more than it needs (data-lightened).
// index.css reads both marks. The runtime components choose their colours themselves.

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
// Dark colours of index.css a text of the design can lie on.
const DARK_BACKGROUNDS = ["--bsr-page", "--bsr-surface", "--bsr-raised"];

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

/** The backgrounds a text of `element` lies on, from its own to the first opaque one. */
const layersUnder = (element: HTMLElement): Rgba[] => {
  const layers: Rgba[] = [];
  for (let node: HTMLElement | null = element; node; node = node.parentElement) {
    layers.push(backgroundOf(getComputedStyle(node)));
    if (layers[layers.length - 1][3] === 1) break;
  }
  return layers;
};

// A field shows its value, and a runtime component's title inherits the text colour of the design around it.
const showsText = (element: HTMLElement): boolean =>
  element.matches("input, select, textarea, .bsr-runtime") ||
  Array.from(element.childNodes).some((node) => node.nodeType === Node.TEXT_NODE && node.textContent!.trim() !== "");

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
  document.querySelectorAll<HTMLElement>("[data-surface], [data-lightened]").forEach((element) => {
    element.removeAttribute("data-surface");
    element.removeAttribute("data-lightened");
    element.style.removeProperty("--design-text");
  });
  if (!dark.matches) return;
  finishFades();
  const body = getComputedStyle(document.body);
  const pageText = body.color;
  const darkBackgrounds = DARK_BACKGROUNDS.map((role) => toRgba(body.getPropertyValue(role).trim()).join());
  const design = document.querySelectorAll<HTMLElement>(".app-container *:not(.bsr-runtime *)");
  const onLight = new Set<HTMLElement | null>();
  let marks: Array<[HTMLElement, "surface" | "lightened", string]> = [];
  for (const element of [document.body, ...Array.from(design)]) {
    if (onLight.has(element.parentElement)) {
      onLight.add(element);
      continue;
    }
    const style = getComputedStyle(element);
    const own = backgroundOf(style);
    if (own[3] >= 0.5 && luminance(own) > LIGHT_BACKGROUND) {
      if (holdsThePage(element)) {
        marks = [[document.body, "surface", "#000"]];
        break;
      }
      // The light text of the dark page does not read here; a text colour of the design does.
      marks.push([element, "surface", style.color === pageText ? "#000" : style.color]);
      if (element === document.body) break;
      onLight.add(element);
    } else if (showsText(element)) {
      const layers = layersUnder(element);
      // On a background of the design's own, the text stays as the design has it.
      if (!darkBackgrounds.includes(layers[layers.length - 1].join())) continue;
      const background = layers.reduceRight((below, layer) => over(layer, below));
      const text = over(toRgba(style.color), background);
      if (contrast(luminance(text), luminance(background)) < READABLE) {
        marks.push([element, "lightened", lighten(text, background)]);
      }
    }
  }
  // Only now that everything is read: a mark changes the colours of what lies in the element.
  marks.forEach(([element, mark, text]) => {
    element.dataset[mark] = "";
    element.style.setProperty("--design-text", text);
  });
  finishFades(); // what was unmarked for a moment does not fade back
};

/** Marks the design now, after every change of a page, and when the device's setting changes. */
export const followDeviceTheme = (): void => {
  const isDesign = ({ target }: MutationRecord): boolean => {
    const runtime = (target as HTMLElement).closest?.(".bsr-runtime");
    return !runtime || runtime === target;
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
