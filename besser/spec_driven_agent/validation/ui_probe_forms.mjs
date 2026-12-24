// Fills in and submits the create forms of the screens ui_probe_driver.mjs opened, and records what
// the backend answered and whether the page then showed the new record.
//
// Only controls labelled as creating something are touched. All of it happens in one browser context
// whose requests reach the check's own servers or nothing (the driver's formGate). A form is judged by
// the POSTs its submit caused; when they do not settle whether it saved, it counts as left out.

const QUIET_MS = 400;
const MAX_FORMS = 3;
const MAX_OPENERS = 4;
const MAX_EXTRAS = 4;
// How long a page gets to show a record after the save's own requests ended.
const SHOW_MS = 2500;
const FORM_MS = 12000;
// How long a screen that did not go quiet on its visit (it polls) is looked at for a create form.
const LOOK_MS = 3000;

// Defined in the page before each use. Values are set through the element's own setter and announced
// with input/change events, which is what a controlled React or Vue field listens to.
const PAGE_JS = String.raw`(() => {
  const seen = (el) => el.getClientRects().length > 0 && getComputedStyle(el).visibility !== "hidden";
  const labels = (el) => [el.getAttribute("aria-label"), el.getAttribute("title"),
    el.tagName === "INPUT" ? el.value : el.innerText].filter(Boolean);
  const label = (el) => labels(el).join(" ");
  // An id is read as words too: "searchForm", "search_form".
  const excluded = (text) => /\b(search|log\s*in|sign\s*in|filter|delete|remove|destroy|edit|update|cancel|reset)(e?s)?\b/i
    .test(text.replace(/([a-z])(?=[A-Z])|_/g, "$1 "));
  // A sign may come first, "+ Add book", or the name an icon font draws as an icon, "person_addNew guest".
  const creates = (text) => [text, text.replace(/^[a-z][a-z0-9_]*\s*(?=[A-Z])/, "")]
    .some((words) => !excluded(words) && /^\W*(create|add|new|save\s+new)\b/i.test(words));
  // One of its labels is enough: a tooltip can say something else than the text. All count before it is pressed.
  const creator = (el) => labels(el).some(creates);
  const pressable = (el) => creator(el) && !el.disabled && !excluded(label(el));
  // A disabled one too: many forms enable it only once their fields are filled in.
  const submitOf = (f) => {
    const all = Array.from(f.elements).filter((el) => el.type === "submit" && seen(el));
    return all.find((el) => !el.disabled) || all[0];
  };
  const fieldsOf = (f) => Array.from(f.elements).filter((el) => /^(INPUT|SELECT|TEXTAREA)$/.test(el.tagName)
    && !["submit", "button", "reset", "hidden", "image"].includes(el.type) && !el.disabled && !el.readOnly && seen(el));
  // "create", "other" (a search, a login), or "unclear": its labels say neither, or both.
  const kind = (f) => {
    const name = f.getAttribute("aria-label") || "", submit = label(submitOf(f));
    const create = creator(submitOf(f)) || creates(name);
    const other = excluded([...["id", "name", "role"].map((key) => f.getAttribute(key)), name, submit].join(" "))
      || f.querySelector('input[type="password"], input[type="search"]') !== null;
    return create === other ? "unclear" : create ? "create" : "other";
  };
  const visible = () => Array.from(document.forms).filter((f) => seen(f) && submitOf(f) && fieldsOf(f).length);
  const forms = () => visible().filter((f) => kind(f) === "create");
  // What says it creates something outside the forms that are tried: buttons, and links that only change the
  // query of this page ("?edit=new"), because other links lead to other screens.
  const creators = () => {
    const tried = forms();
    return Array.from(document.querySelectorAll("button, [role=button], a[href*='?']"))
      .filter((el) => seen(el) && creator(el) && !tried.includes(el.form || el.closest("form"))
        && (el.tagName === "A" ? el.origin + el.pathname === location.origin + location.pathname : !el.closest("a")));
  };
  // The ones that are pressed; those in a table, a list or the navigation come once per row or on every screen.
  // None on a page that already shows a create form, which could be taken for the one the button opens.
  const openers = () => forms().length ? []
    : creators().filter((el) => pressable(el) && !el.form && !el.closest("form, table, nav, li"));
  // Buttons of the form that do not submit it: one can add the part of the record that is missing.
  const extras = (f) => Array.from(f?.elements || [])
    .filter((el) => el.tagName === "BUTTON" && el.type === "button" && seen(el) && pressable(el));
  const set = (el, value) => {
    const owner = { INPUT: HTMLInputElement, SELECT: HTMLSelectElement, TEXTAREA: HTMLTextAreaElement }[el.tagName];
    Object.getOwnPropertyDescriptor(owner.prototype, "value").set.call(el, value);
    el.dispatchEvent(new Event("input", { bubbles: true }));
    el.dispatchEvent(new Event("change", { bubbles: true }));
  };
  const number = (el, wanted) => String(Math.max(el.min === "" ? -Infinity : Number(el.min),
    Math.min(wanted, el.max === "" ? Infinity : Number(el.max))));
  const valueFor = (el, marker) => {
    switch (el.type) {
      case "number": case "range": return number(el, Number(marker) || 1);
      case "date": return el.min || "2030-01-15";
      case "datetime-local": return el.min || "2030-01-15T10:00";
      case "time": return "10:00";
      case "month": return "2030-01";
      case "week": return "2030-W03";
      case "email": return marker + "@example.com";
      case "url": return "https://example.com/" + marker;
      case "tel": return "+352" + marker.replace(/\D/g, "").padStart(6, "0");
      case "color": return "#336699";
      default: return el.maxLength > 0 ? marker.slice(-el.maxLength) : marker;
    }
  };
  return {
    // "other": something may create a record and is not tried.
    counts: () => ({ forms: forms().length, openers: openers().length,
      other: creators().length > openers().length || visible().some((f) => kind(f) === "unclear") }),
    open: (index) => {
      const opener = openers()[index];
      opener?.click();
      return Boolean(opener);
    },
    // The number of fields still without a value; a field kind it cannot fill counts as one.
    fill: (index, marker) => {
      const form = forms()[index];
      if (!form) return null;
      for (const el of fieldsOf(form)) {
        if (el.type === "checkbox") { if (!el.checked) el.click(); continue; }
        if (el.type === "radio") {
          if (!fieldsOf(form).some((o) => o.type === "radio" && o.name === el.name && o.checked)) el.click();
          continue;
        }
        if (el.type === "file") continue;
        if (el.tagName === "SELECT") {
          const option = Array.from(el.options).find((o) => o.value !== "" && !o.disabled);
          if (option && !Array.from(el.selectedOptions).some((o) => o.value !== "")) set(el, option.value);
          continue;
        }
        if (!el.value) set(el, valueFor(el, marker));
      }
      // With the ones it does not touch: read-only, disabled, or a file input hidden behind its label.
      const empty = Array.from(form.elements).filter((el) => /^(INPUT|SELECT|TEXTAREA)$/.test(el.tagName) && !el.value
        && !["checkbox", "radio", "hidden", "submit", "button", "reset", "image"].includes(el.type)
        && (seen(el) || el.type === "file")).length;
      return empty + form.querySelectorAll(
        "[role=combobox], [role=listbox], [contenteditable=true], [aria-haspopup=listbox], [aria-haspopup=dialog]").length;
    },
    extras: (index) => extras(forms()[index]).length,
    extra: (index, at) => extras(forms()[index])[at]?.click(),
    submit: (index) => {
      const form = forms()[index];
      if (!form || !form.checkValidity() || submitOf(form).disabled) return false;
      submitOf(form).click();
      return true;
    },
    shows: (marker) => (document.body.innerText || "").toLowerCase().includes(marker),
  };
})()`;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Whether a request's stack, followed back through promises and timers, starts at Tab.run("submit(...)").
const fromSubmit = (stack) => Boolean(stack)
  && (stack.callFrames.some((frame) => frame.url === "besser-submit") || fromSubmit(stack.parent));

// One tab of the forms' context: evaluates in the page, waits for its network to go quiet and keeps
// the POSTs a submit caused.
class Tab {
  static async open(cdp, gate, browserContextId, url, end) {
    const tab = Object.assign(new Tab(), { cdp, browserContextId, end, posts: new Map(), inflight: new Set(),
      sockets: new Set(), last: Date.now(), loaded: false });
    tab.listener = (message) => {
      if (tab.sessionId && message.sessionId === tab.sessionId) tab.on(message.method, message.params || {});
    };
    cdp.listeners.add(tab.listener);
    try {
      const { targetId } = await cdp.send("Target.createTarget", { url: "about:blank", browserContextId });
      ({ sessionId: tab.sessionId } = await cdp.send("Target.attachToTarget", { targetId, flatten: true }));
      for (const domain of ["Runtime", "Network", "Page"]) await tab.send(`${domain}.enable`);
      await tab.send("Runtime.setAsyncCallStackDepth", { maxDepth: 64 });
      const passed = gate.passed;
      await tab.send("Page.navigate", { url });
      tab.quiet = await tab.settle();
      if (gate.passed === passed) throw new Error("the page was not loaded through the gate");
      return tab;
    } catch (error) {
      await tab.close();
      throw error;
    }
  }

  on(method, p) {
    if (method === "Network.requestWillBeSent") {
      this.last = Date.now();
      if (p.type !== "EventSource") this.inflight.add(p.requestId);
      // A form without a handler of its own posts by loading a page.
      if (p.request.method === "POST" && (p.type === "Document" || fromSubmit(p.initiator.stack))) {
        this.posts.set(p.requestId, { id: p.requestId, url: p.request.url });
      }
    } else if (method === "Network.responseReceived") {
      if (this.posts.has(p.requestId)) this.posts.get(p.requestId).status = p.response.status;
    } else if (method === "Network.loadingFinished" || method === "Network.loadingFailed") {
      this.last = Date.now();
      this.inflight.delete(p.requestId);
    } else if (method === "Network.webSocketCreated") {
      this.sockets.add(p.requestId); // until it is connected
    } else if (method === "Network.webSocketHandshakeResponseReceived") {
      if (p.response.status === 101) this.sockets.delete(p.requestId);
    } else if (method === "Page.loadEventFired") {
      this.loaded = true;
      this.last = Date.now();
    } else if (method === "Page.javascriptDialogOpening") {
      // An open dialog stops the page; the check never confirms what one asks.
      this.send("Page.handleJavaScriptDialog", { accept: false }).catch(() => {});
    }
  }

  // A page that hangs does not hold the check past this tab's end.
  send(method, params = {}) {
    return this.cdp.send(method, params, this.sessionId, Math.max(1000, this.end - Date.now()));
  }

  // The quiet time starts over: what this does to the page can take a moment to reach the network.
  async run(call) {
    this.last = Date.now();
    const expression = `${PAGE_JS}.${call}\n//# sourceURL=besser-${call.split("(")[0]}`;
    return (await this.send("Runtime.evaluate", { expression, returnByValue: true })).result?.value;
  }

  async settle() {
    while (Date.now() < this.end) {
      if (this.loaded && this.inflight.size === 0 && Date.now() - this.last >= QUIET_MS) return true;
      await sleep(50);
    }
    return false;
  }

  async reload() {
    this.loaded = false;
    await this.send("Page.reload");
    return this.settle();
  }

  // With every other tab and window the page opened.
  async close() {
    this.cdp.listeners.delete(this.listener);
    const { targetInfos = [] } = await this.cdp.send("Target.getTargets").catch(() => ({}));
    await Promise.all(targetInfos
      .filter((target) => target.type === "page" && target.browserContextId === this.browserContextId)
      .map(({ targetId }) => this.cdp.send("Target.closeTarget", { targetId }).catch(() => {})));
  }
}

// Top-level body fields the backend answered it did not get at all (FastAPI's 422 "missing").
function missingFields(body) {
  try {
    return JSON.parse(body).detail.filter((e) => e.type === "missing" && e.loc.length === 2 && e.loc[0] === "body")
      .map((e) => String(e.loc[1]));
  } catch {
    return [];
  }
}

// Fill in and submit form ``index`` once; what its save came to, or null when that is not certain.
async function submitForm(tab, index, marker) {
  const fill = () => tab.run(`fill(${index}, "${marker}")`);
  await fill();
  await sleep(100); // a field can depend on another one's value
  const unfilled = await fill();
  tab.posts.clear();
  if (!(await tab.run(`submit(${index})`)) || !(await tab.settle())) return null;
  const answered = [...tab.posts.values()].filter((post) => post.status);
  const refused = answered.filter((post) => post.status >= 400);
  if (!answered.length || (refused.length && (unfilled || refused.length < answered.length))) return null;
  const [{ id, url, status }] = answered;
  const { body } = status === 422 ? await tab.send("Network.getResponseBody", { requestId: id }).catch(() => ({})) : {};
  return { path: new URL(url).pathname, status, missing: missingFields(body) };
}

// Try form ``index`` of the page, after pressing ``opener`` when it is given; null when it could not be judged.
async function tryForm(tab, opener, index, marker) {
  if (opener !== null) {
    if (!(await tab.run(`open(${opener})`))) return null;
    await tab.settle();
  }
  let result = await submitForm(tab, index, marker);
  // A missing part can sit behind a button of the form ("add a line").
  const extras = result?.status >= 400 ? Math.min(await tab.run(`extras(${index})`), MAX_EXTRAS) : 0;
  for (let at = 0; at < extras && result.status >= 400; at += 1) {
    await tab.run(`extra(${index}, ${at})`);
    const again = await submitForm(tab, index, marker);
    // A save to another address is that of another form, which the button opened.
    if (again?.path === result.path) result = again;
  }
  if (!result || result.status >= 400) return result;
  const shows = () => tab.run(`shows("${marker}")`);
  const until = Math.min(Date.now() + SHOW_MS, tab.end);
  while (!(result.shown = await shows()) && Date.now() < until) await sleep(100);
  if (!result.shown) {
    // A WebSocket that does not connect here may be what tells the page of a new record.
    if (tab.sockets.size || !(await tab.reload())) return null;
    // Only a page that shows the record once loaded again was out of date; any other one may not list it.
    result.shown_after_reload = await shows();
  }
  return result;
}

// ``screens``: [{route, url}]. Each result goes to ``record`` as it is known; true when some form was left out.
export async function tryForms({ cdp, gate, screens, deadline, record }) {
  const { browserContextId } = await cdp.send("Target.createBrowserContext",
    { proxyServer: gate.address, proxyBypassList: "<-loopback>" }); // loopback too, which a browser leaves out itself
  await cdp.send("Browser.setDownloadBehavior", { behavior: "deny", browserContextId });
  // ``use`` on a fresh tab of the screen; null when the page cannot be driven, which says nothing about the app.
  const onTab = async (url, use, ms = FORM_MS) => {
    let tab;
    try {
      tab = await Tab.open(cdp, gate, browserContextId, url, Math.min(Date.now() + ms, deadline));
      return await use(tab);
    } catch {
      return null;
    } finally {
      await tab?.close();
    }
  };
  let number = 0;
  let left = false;
  for (const { route, url, idle } of screens) {
    if (Date.now() + FORM_MS > deadline) return true;
    const look = async (tab) => ({ quiet: tab.quiet, ...await tab.run("counts()") });
    const { quiet, forms = 0, openers = 0, other = true } = (await onTab(url, look, idle ? FORM_MS : LOOK_MS)) || {};
    if (other || forms > MAX_FORMS || openers > MAX_OPENERS || (!quiet && forms + openers > 0)) left = true;
    const tries = !quiet ? [] : [...Array(Math.min(forms, MAX_FORMS)).keys()].map((index) => [null, index])
      .concat([...Array(Math.min(openers, MAX_OPENERS)).keys()].map((opener) => [opener, 0]));
    for (const [opener, index] of tries) {
      if (Date.now() + FORM_MS > deadline) return true;
      number += 1;
      const submit = (marker) => onTab(url, (tab) => tab.quiet ? tryForm(tab, opener, index, marker) : null);
      let result = await submit(`formcheck${number}`);
      // It can be the values that were refused (a number already taken, text for digits): once more, with digits.
      if (result?.status >= 400) result = (await submit(String(7310000 + number))) || result;
      if (result) record({ route, form_id: `${opener ?? "visible"}:${index}`, ...result });
      else left = true;
    }
  }
  return left;
}
