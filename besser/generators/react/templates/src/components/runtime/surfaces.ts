// While the device is dark, the app takes the dark colours of src/index.css, and what the design colours itself keeps
// its colours. A design is made in the light, so its text has to stay readable where the two meet:
//  - an element with a light background or a picture of its own keeps the light look, with all that lies on it
//    (data-surface); when the whole page lies on it, so does what is around the page: the footer, and what a wide part
//    uncovers. A picture lies on white, as it did in the light, where the dark page would show through it (data-paper);
//  - a text too dark for the dark page or card it lies on is lightened, no more than it needs (data-lightened);
//  - where the dark page shows through a background, a text that does not read on what is seen there is lightened or
//    darkened, whichever changes it less (data-moved). The background stays as the design has it. While the design
//    changes the colours itself, as in a button that is pointed at, the text has the colour of the design (showMoved).
// index.css reads the other marks. The runtime components choose their colours themselves, but what a hand-written
// column of src/extensions.tsx shows in a table (.bsr-extension) is part of the design.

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
// A browser rounds the colour of every layer: what aims at 4.5 can end just below it.
const SAFELY_READABLE = 4.6;
const STEP = 0.05;
// Dark colours of index.css a text of the design can lie on.
const SELECTED = "--bsr-selected";
const DARK_BACKGROUNDS = ["--bsr-page", "--bsr-surface", "--bsr-raised", SELECTED];
const EXTENSION = ".bsr-extension";
// How a design changes a colour without a change of the page: in what is pointed at, pressed, in focus, chosen or open.
const STATE = /:(hover|active|focus|checked|disabled)|\[open\]/;

const dark = window.matchMedia("(prefers-color-scheme: dark)");
const movedStyle = document.head.appendChild(document.createElement("style"));
const pixel = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
const parsed = new Map<string, Rgba>();
// What is in a STATE the design has colours for: its selector, and what it selected when the page was looked at.
let inState = "";
let held: HTMLElement[] = [];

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

/** `color` mixed with white (255) or black (0) until its contrast to `background` is `wanted`. */
const towards = (end: number, color: Rgba, background: Rgba, wanted: number): number[] => {
  for (let part = STEP; part < 1; part += STEP) {
    const mixed = color.slice(0, 3).map((value) => Math.round(value + (end - value) * part));
    if (contrast(luminance(mixed), luminance(background)) >= wanted) return mixed;
  }
  return [end, end, end];
};

/** `color` mixed with white until it reads on a dark `background` as well as it does on white. */
const lighten = (color: Rgba, background: Rgba): string =>
  `rgb(${towards(255, color, background, Math.max(READABLE, contrast(luminance(color), 1))).join(", ")})`;

/** `color` lightened or darkened until it reads on `background`, whichever changes it less. One of the two always reads. */
const readable = (color: Rgba, background: Rgba): string => {
  const change = (mixed: number[]): number => mixed.reduce((sum, value, i) => sum + Math.abs(value - color[i]), 0);
  const [nearest] = [255, 0].map((end) => towards(end, color, background, SAFELY_READABLE))
    .filter((mixed) => contrast(luminance(mixed), luminance(background)) >= READABLE)
    .sort((a, b) => change(a) - change(b));
  return `rgb(${nearest.join(", ")})`;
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

const hasBackground = (style: CSSStyleDeclaration): boolean =>
  style.backgroundImage !== "none" || toRgba(style.backgroundColor)[3] > 0;

/** The colour seen under a text of `element` where only plain colours lie over the dark page. It is not known where a
 *  picture, a gradient or a faded part is among them. */
const seenUnder = (element: HTMLElement, onDark: (layers: Rgba[]) => boolean): Rgba | undefined => {
  const layers: Rgba[] = [];
  for (let node: HTMLElement | null = element; node; node = node.parentElement) {
    const style = getComputedStyle(node);
    if (style.backgroundImage !== "none" || style.opacity !== "1") return undefined;
    layers.push(toRgba(style.backgroundColor));
    if (layers[layers.length - 1][3] === 1) break;
  }
  return onDark(layers) ? layers.reduceRight((below, layer) => over(layer, below)) : undefined;
};

/** Where the text of `element` stands, line by line. */
const linesOf = (element: HTMLElement): DOMRect[] => {
  if (element.matches("input, select, textarea")) return Array.from(element.getClientRects());
  const range = document.createRange();
  return Array.from(element.childNodes).filter((node) => node.nodeType === Node.TEXT_NODE).flatMap((node) => {
    range.selectNodeContents(node);
    return Array.from(range.getClientRects());
  });
};

/** The rules for a STATE among `rules`: what each selects, and the properties it sets. */
const stateRules = (rules: CSSRuleList, around = ""): Array<[string, string[]]> =>
  Array.from(rules).flatMap((rule) => {
    const { cssRules, media, selectorText, style } = rule as Partial<CSSStyleRule & CSSMediaRule>;
    if (media && !window.matchMedia(media.mediaText).matches) return [];
    // Tailwind writes hover:bg-white as a rule in the rule of the class.
    const nested = selectorText?.includes("&") ? selectorText.replace(/&/g, `:is(${around})`) : `:is(${around}) :is(${selectorText})`;
    const selector = !selectorText ? around : around ? nested : selectorText;
    const own: Array<[string, string[]]> = style && STATE.test(selector)
      ? [[selector.replace(/::(before|after)/g, ""), Array.from(style)]] : [];
    return cssRules ? [...own, ...stateRules(cssRules, selector)] : own;
  });

/** Shows the moved texts in their new colour, which is chosen for what is seen at rest. In a STATE that changes the
 *  background a text has its own colour, and in one that changes the text the rules of the design decide. Returns the
 *  selector of what is in such a STATE. */
const showMoved = (): string => {
  const rules = Array.from(document.styleSheets)
    // The style sheet of another site, a web font, cannot be read.
    .filter(({ href, ownerNode }) => ownerNode !== movedStyle && (!href || href.startsWith(`${window.location.origin}/`)))
    .flatMap((sheet) => stateRules(sheet.cssRules));
  const setting = (property: RegExp): string =>
    `:is(${rules.filter(([, set]) => set.some((name) => property.test(name))).map(([selector]) => selector).join(", ")})`;
  const text = setting(/^(color$|--(?!tw-))/);
  const background = setting(/^background/);
  const atRest = `[data-moved][data-moved]:not(${text}, ${text} *)`;
  const css = `@layer base {
    ${atRest} { color: var(--moved-text) !important; }
    ${atRest}:is(${background}, ${background} *) { color: var(--own-text) !important; }
  }`;
  if (movedStyle.textContent !== css) movedStyle.textContent = css;
  return `${text}, ${background}`;
};

/** The texts that do not read where the dark page shows through a background, each with a colour that does and its own. */
const moveTexts = (design: HTMLElement[], onDark: (layers: Rgba[]) => boolean): Array<[HTMLElement, string, string]> => {
  // What is painted under a text without being around it, like the photo under a caption, hides the colour there too.
  const painted = design
    .filter((element) => element.matches("img, svg, video, canvas, .bsr-runtime") || hasBackground(getComputedStyle(element)))
    .map((element): [HTMLElement, DOMRect[]] => [element, Array.from(element.getClientRects())]);
  const isClear = (element: HTMLElement): boolean => {
    const others = painted.filter(([other]) => !other.contains(element)).flatMap(([, boxes]) => boxes);
    const lines = linesOf(element);
    return lines.length > 0 && !lines.some(({ top, bottom, left, right }) => others.some((box) =>
      box.top < (top + bottom) / 2 && box.bottom > (top + bottom) / 2 && box.left < right && box.right > left));
  };
  const texts: Array<[HTMLElement, string, string]> = [];
  for (const element of design) {
    const style = getComputedStyle(element);
    const shows = showsText(element);
    // A runtime component chooses the colours of what is in it itself, and a STATE shows others than those at rest.
    const judged = shows && !element.closest(".bsr-runtime") && !held.some((part) => part.contains(element));
    const background = judged ? seenUnder(element, onDark) : undefined;
    const text = background && over(toRgba(style.color), background);
    if (text && contrast(luminance(text), luminance(background)) < READABLE && isClear(element)) {
      texts.push([element, readable(text, background), style.color]);
    } else if ((shows || hasBackground(style))
        && texts.some(([other, , before]) => before === style.color && other.contains(element))) {
      texts.push([element, style.color, style.color]); // it would inherit the new colour, but keeps its own
    }
  }
  return texts;
};

const markDesign = (): void => {
  document.querySelectorAll<HTMLElement>("[data-surface], [data-lightened], [data-moved]").forEach((element) => {
    ["data-surface", "data-paper", "data-lightened", "data-moved"].forEach((mark) => element.removeAttribute(mark));
    ["--design-text", "--moved-text", "--own-text"].forEach((color) => element.style.removeProperty(color));
  });
  held = [];
  if (!dark.matches) return;
  inState = showMoved();
  finishFades();
  const body = getComputedStyle(document.body);
  const pageText = body.color;
  const colourOf = (role: string): Rgba => toRgba(body.getPropertyValue(role).trim());
  const darkBackgrounds = DARK_BACKGROUNDS.map((role) => colourOf(role).join());
  const onDark = (layers: Rgba[]): boolean => darkBackgrounds.includes(layers[layers.length - 1].join());
  const selected = colourOf(SELECTED);
  const design = Array.from(
    document.querySelectorAll<HTMLElement>(`.app-container *:not(.bsr-runtime *), ${EXTENSION} *`));
  held = design.filter((element) => element.matches(inState));
  let surface: HTMLElement | null = null;
  let marks: Array<[HTMLElement, "surface" | "paper" | "lightened", string]> = [];
  for (const element of [document.body, ...design]) {
    if (surface?.contains(element)) continue; // light with it
    const style = getComputedStyle(element);
    const own = backgroundOf(style);
    const picture = style.backgroundImage.includes("url(");
    if (picture || (own[3] >= 0.5 && luminance(own) > LIGHT_BACKGROUND)) {
      if (holdsThePage(element)) {
        marks = [[document.body, "surface", "#000"]];
        break;
      }
      // The light text of the dark page does not read here; a text colour of the design does.
      const text = style.color === pageText ? "#000" : style.color;
      marks.push([element, "surface", text]);
      if (element === document.body) break;
      surface = element;
      const seeThrough = picture && toRgba(style.backgroundColor)[3] === 0;
      if (seeThrough && onDark(layersUnder(element, selected))) marks.push([element, "paper", text]);
    } else if (showsText(element)) {
      const layers = layersUnder(element, selected);
      // On a background of the design's own, the text stays as the design has it.
      if (!onDark(layers)) continue;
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
  // The marks above decide what a text looks like, so whether it reads on a see-through background is seen only now.
  const texts = moveTexts(design, onDark);
  texts.forEach(([element, text, own]) => {
    element.dataset.moved = "";
    element.style.setProperty("--moved-text", text);
    element.style.setProperty("--own-text", own);
  });
  if (texts.length > 0) finishFades();
};

/** Marks the design now, after every change of a page, and when the device's setting changes. */
export const followDeviceTheme = (): void => {
  // What a component changes in itself is no change of the design, but new rows can hold hand-written columns.
  const isDesign = ({ target, type }: MutationRecord | Event): boolean => {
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
  // Only a loaded picture has its size, so what lies on it is known now.
  document.addEventListener("load", (event) => { if (isDesign(event)) update(); }, true);
  // What was in a STATE when the page was looked at is seen at rest only now.
  ["mouseout", "focusout"].forEach((end) => document.addEventListener(end, () => {
    if (held.some((element) => !element.matches(inState))) update();
  }));
  update();
};
