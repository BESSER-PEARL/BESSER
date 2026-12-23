// While the device is dark, the app takes the dark colours of src/index.css, and what the design colours itself keeps
// its colours. A design is made in the light, so its text has to stay readable where the two meet:
//  - an element with a light background of its own keeps the light look, with all that lies on it;
//  - so does a card, or the whole page, on which the design writes dark text: it was made for a light one.
// Both are marked with data-surface, which index.css reads. The runtime components choose their colours themselves.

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
// WCAG's lowest contrast, for large text: below it the text was not meant for a dark page.
const LOWEST_CONTRAST = 3;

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

/** The background an element paints itself (the first colour of a gradient), or null when it lets the one below through. */
const ownBackground = (style: CSSStyleDeclaration): Rgba | null => {
  const gradient = /gradient\(.*?(\w+\([^()]*\))/.exec(style.backgroundImage);
  const rgba = toRgba(gradient ? gradient[1] : style.backgroundColor);
  return rgba[3] >= 0.5 ? rgba : null;
};

const hasText = (element: HTMLElement): boolean =>
  Array.from(element.childNodes).some((node) => node.nodeType === Node.TEXT_NODE && node.textContent!.trim() !== "");

/** The element that paints what the text of `element` lies on. */
const painterOf = (element: HTMLElement): HTMLElement => {
  let node = element;
  while (node !== document.body && node.parentElement && !ownBackground(getComputedStyle(node))) node = node.parentElement;
  return node;
};

const markSurfaces = (): void => {
  document.querySelectorAll("[data-surface]").forEach((element) => element.removeAttribute("data-surface"));
  if (!dark.matches) return;
  const body = getComputedStyle(document.body);
  const pageText = body.color;
  const [page, card] = ["--bsr-page", "--bsr-surface"].map((role) => toRgba(body.getPropertyValue(role).trim()).join());
  const design = document.querySelectorAll<HTMLElement>(".app-container *:not(.bsr-runtime *)");
  for (const element of [document.body, ...Array.from(design)]) {
    const style = getComputedStyle(element);
    const background = ownBackground(style);
    if (background && luminance(background) > LIGHT_BACKGROUND) {
      // "light" also takes the page's light text colour; a text colour of the design's own stays.
      element.dataset.surface = style.color === pageText ? "light" : "own-text";
    } else if (hasText(element)) {
      const painter = painterOf(element);
      const behind = ownBackground(getComputedStyle(painter));
      if (!behind || contrast(luminance(toRgba(style.color)), luminance(behind)) >= LOWEST_CONTRAST) continue;
      if (behind.join() === card) {
        painter.dataset.surface = "light";
      } else if (behind.join() === page) {
        document.body.dataset.surface = "light";
        return;
      }
    }
  }
};

/** Marks the surfaces now, after every change of a page, and when the device's setting changes. */
export const followDeviceTheme = (): void => {
  const isDesign = ({ target }: MutationRecord): boolean => {
    const runtime = (target as HTMLElement).closest?.(".bsr-runtime");
    return !runtime || runtime === target;
  };
  new MutationObserver((changes) => {
    if (changes.some(isDesign)) markSurfaces();
  }).observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ["class", "style"] });
  dark.addEventListener("change", () => {
    // A colour that is fading to its dark value would be read as the light one.
    document.getAnimations().forEach((animation) => {
      if (animation instanceof CSSTransition) animation.finish();
    });
    markSurfaces();
  });
  markSurfaces();
};
