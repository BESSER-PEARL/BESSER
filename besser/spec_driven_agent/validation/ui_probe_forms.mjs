// Fills in and submits the create forms of the screens ui_probe_driver.mjs opened, and records what
// the backend answered and whether the page then showed the new record.
//
// Only clearly labelled create controls are touched. A matching backend POST then confirms creation;
// an uncertain control is left alone and reported as not checked.

const QUIET_MS = 400;
const MAX_OPENERS = 4;
const MAX_FORMS = 3;
// How long a page gets to show a record after the save's own requests ended.
const SHOW_MS = 2500;
const FORM_MS = 12000;

// Defined in the page before each use. Values are set through the element's own setter and announced
// with input/change events, which is what a controlled React or Vue field listens to.
const PAGE_JS = String.raw`(() => {
  const seen = (el) => el.getClientRects().length > 0 && getComputedStyle(el).visibility !== "hidden";
  const label = (el) => [el?.getAttribute("aria-label"), el?.getAttribute("title"), el?.textContent,
    el?.tagName === "INPUT" ? el.value : ""].filter(Boolean).join(" ").trim();
  const excluded = (text) => /\b(search|log\s*in|sign\s*in|filter|delete|remove|destroy|edit|update|cancel|reset)\b/i.test(text);
  const creates = (text) => !excluded(text) && /^(create|add|new)\b|^save\s+new\b/i.test(text.trim());
  const candidates = () => Array.from(document.forms).filter((f) => seen(f) && submitOf(f) && fieldsOf(f).length);
  const clearCreate = (f) => {
    const context = [f.id, f.name, f.getAttribute("aria-label"), f.getAttribute("role")].filter(Boolean).join(" ");
    return !excluded(context) && !excluded(label(submitOf(f))) && !f.querySelector('input[type="password"], input[type="search"]')
      && (creates(label(submitOf(f))) || creates(f.getAttribute("aria-label") || ""));
  };
  const forms = () => candidates().filter(clearCreate);
  const submitOf = (f) => Array.from(f.elements).find((el) => el.type === "submit" && seen(el) && !el.disabled);
  const fieldsOf = (f) => Array.from(f.elements).filter((el) => /^(INPUT|SELECT|TEXTAREA)$/.test(el.tagName)
    && !["submit", "button", "reset", "hidden", "image"].includes(el.type) && !el.disabled && !el.readOnly && seen(el));
  // Buttons, and links that only change the query of this page ("?edit=new"): other links lead to other screens.
  const buttons = () => Array.from(document.querySelectorAll("button, [role=button], a[href*='?']"))
    .filter((el) => seen(el) && !el.disabled && !el.closest("form, table, nav, li")
      && (el.tagName === "A" ? el.origin + el.pathname === location.origin + location.pathname : !el.closest("a")));
  const openers = () => buttons().filter((el) => creates(label(el)));
  const otherButtons = (f) => Array.from(f?.elements || [])
    .filter((el) => el.tagName === "BUTTON" && el.type === "button" && seen(el) && !el.disabled);
  const extras = (f) => otherButtons(f).filter((el) => creates(label(el)));
  const set = (el, value) => {
    const owner = { INPUT: HTMLInputElement, SELECT: HTMLSelectElement, TEXTAREA: HTMLTextAreaElement }[el.tagName];
    Object.getOwnPropertyDescriptor(owner.prototype, "value").set.call(el, value);
    el.dispatchEvent(new Event("input", { bubbles: true }));
    el.dispatchEvent(new Event("change", { bubbles: true }));
  };
  const number = (el) => {
    const low = el.min === "" ? null : Number(el.min), high = el.max === "" ? null : Number(el.max);
    if (low !== null) return String(Math.max(low, Math.min(1, high ?? 1)));
    return String(high === null ? 1 : Math.min(1, high));
  };
  const valueFor = (el, marker) => {
    switch (el.type) {
      case "number": case "range": return number(el);
      case "date": return el.min || "2030-01-15";
      case "datetime-local": return el.min || "2030-01-15T10:00";
      case "time": return "10:00";
      case "month": return "2030-01";
      case "week": return "2030-W03";
      case "email": return marker + "@example.com";
      case "url": return "https://example.com/" + marker;
      case "tel": return "+352000000";
      case "color": return "#336699";
      default: return el.maxLength > 0 ? marker.slice(0, el.maxLength) : marker;
    }
  };
  return {
    counts: () => ({ forms: forms().length, openers: openers().length,
      uncertain: candidates().some((f) => !clearCreate(f) || otherButtons(f).some((el) =>
        !creates(label(el)) && !excluded(label(el)))) || buttons().some((el) => !creates(label(el))) }),
    open: (index) => { const el = openers()[index]; if (el) el.click(); return Boolean(el); },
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
        if (!el.value || el.type === "text" || el.tagName === "TEXTAREA") set(el, valueFor(el, marker));
      }
      // With the ones it does not touch: read-only, disabled, or a file input hidden behind its label.
      const empty = Array.from(form.elements).filter((el) => /^(INPUT|SELECT|TEXTAREA)$/.test(el.tagName) && !el.value
        && !["checkbox", "radio", "hidden", "submit", "button", "reset", "image"].includes(el.type)
        && (seen(el) || el.type === "file")).length;
      return empty + form.querySelectorAll(
        "[role=combobox], [role=listbox], [contenteditable=true], [aria-haspopup=listbox], [aria-haspopup=dialog]").length;
    },
    // Buttons of the form that do not submit it: one of them can add the part of the record that is missing.
    extras: (index) => extras(forms()[index]).length,
    extra: (index, at) => extras(forms()[index])[at]?.click(),
    submit: (index) => {
      const form = forms()[index];
      if (!form || !form.checkValidity()) return false;
      submitOf(form).click();
      return true;
    },
    shows: (marker) => (document.body.innerText || "").toLowerCase().includes(marker),
  };
})()`;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Intercept before navigation, field events or clicks can send a request. Screen reads allow no
// writes; a submit allows only POSTs to an exact collection of a server this check owns.
export async function guardRequests(cdp, sessionId, permits = () => false, blocked = () => {}) {
  const listener = (message) => {
    if (message.sessionId !== sessionId || message.method !== "Fetch.requestPaused") return;
    const { requestId, request } = message.params;
    const allowed = ["GET", "HEAD", "OPTIONS"].includes(request.method) || permits(request);
    if (!allowed) blocked();
    cdp.send(allowed ? "Fetch.continueRequest" : "Fetch.failRequest",
      allowed ? { requestId } : { requestId, errorReason: "BlockedByClient" }, sessionId).catch(() => {});
  };
  cdp.listeners.add(listener);
  try {
    await cdp.send("Network.setBypassServiceWorker", { bypass: true }, sessionId);
    await cdp.send("Fetch.enable", { patterns: [{ urlPattern: "*", requestStage: "Request" }] }, sessionId);
  } catch (error) {
    cdp.listeners.delete(listener);
    throw error;
  }
  return () => cdp.listeners.delete(listener);
}

// One tab: evaluates in the page, waits for its network to go quiet and keeps the POSTs it sent.
class Tab {
  static async open(cdp, url, end, collectionAt) {
    const { targetId } = await cdp.send("Target.createTarget", { url: "about:blank" });
    const { sessionId } = await cdp.send("Target.attachToTarget", { targetId, flatten: true });
    const tab = new Tab();
    Object.assign(tab, { cdp, targetId, sessionId, end, posts: [], inflight: new Set(), last: Date.now(), loaded: false });
    tab.listener = (message) => { if (message.sessionId === sessionId) tab.on(message.method, message.params || {}); };
    cdp.listeners.add(tab.listener);
    for (const domain of ["Runtime", "Network", "Page"]) await tab.send(`${domain}.enable`);
    tab.unguard = await guardRequests(cdp, sessionId,
      (request) => tab.submitting && request.method === "POST" && Boolean(collectionAt(request.url)),
      () => { tab.blocked = true; });
    await tab.send("Page.navigate", { url });
    tab.quiet = await tab.settle();
    return tab;
  }

  on(method, p) {
    if (method === "Network.requestWillBeSent") {
      this.last = Date.now();
      if (p.type !== "EventSource") this.inflight.add(p.requestId);
      if (p.request.method === "POST") this.posts.push({ id: p.requestId, url: p.request.url });
    } else if (method === "Network.responseReceived") {
      const post = this.posts.find((item) => item.id === p.requestId);
      if (post) post.status = p.response.status;
    } else if (method === "Network.loadingFinished" || method === "Network.loadingFailed") {
      this.last = Date.now();
      this.inflight.delete(p.requestId);
    } else if (method === "Page.loadEventFired") {
      this.loaded = true;
      this.last = Date.now();
    } else if (method === "Page.javascriptDialogOpening") {
      // An open dialog stops the page; the check never confirms what one asks.
      this.send("Page.handleJavaScriptDialog", { accept: false }).catch(() => {});
    }
  }

  send(method, params = {}) { return this.cdp.send(method, params, this.sessionId); }

  async run(call) {
    const answer = await this.send("Runtime.evaluate", { expression: `${PAGE_JS}.${call}`, returnByValue: true });
    return answer.result?.value;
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

  async close() {
    this.unguard?.();
    this.cdp.listeners.delete(this.listener);
    await this.cdp.send("Target.closeTarget", { targetId: this.targetId }).catch(() => {});
  }
}

// Top-level body fields the backend answered it did not get at all (FastAPI's 422 "missing").
function missingFields(body) {
  try {
    const detail = JSON.parse(body).detail;
    return Array.isArray(detail) ? detail.filter((e) => e.type === "missing" && e.loc?.length === 2 && e.loc[0] === "body")
      .map((e) => String(e.loc[1])) : [];
  } catch {
    return [];
  }
}

// Fill in and submit form ``index``; what its create request came to, or null when it sent none.
async function submitForm(tab, index, marker, collectionAt) {
  const fill = async () => {
    await tab.run(`fill(${index}, ${JSON.stringify(marker)})`);
    await sleep(100); // a field can depend on another one's value
    return tab.run(`fill(${index}, ${JSON.stringify(marker)})`);
  };
  const send = async () => {
    const from = tab.posts.length;
    tab.submitting = true;
    try {
      if (!(await tab.run(`submit(${index})`))) return null;
      await sleep(100);
      if (!(await tab.settle())) throw new Error("the page did not go quiet after the submit");
      const post = tab.posts.slice(from).find((item) => item.status && collectionAt(item.url));
      if (!post) return null;
      const body = post.status === 422
        ? (await tab.send("Network.getResponseBody", { requestId: post.id }).catch(() => ({}))).body : "";
      return { path: collectionAt(post.url), status: post.status, missing: missingFields(body) };
    } finally {
      tab.submitting = false;
    }
  };
  let unfilled = await fill();
  if (unfilled === null || unfilled === undefined) return null;
  let sent = await send();
  // A missing part can sit behind a button of the form ("add a line"): try each before saying so.
  const extras = sent?.missing.length ? await tab.run(`extras(${index})`) : 0;
  for (let at = 0; at < Math.min(extras, MAX_OPENERS) && sent?.missing.length; at += 1) {
    await tab.run(`extra(${index}, ${at})`);
    await sleep(100);
    const left = await fill();
    if (left === null || left === undefined) { // that button closed the form
      if (at < extras - 1) return null; // and one of the others may add the part
      break;
    }
    unfilled = left;
    sent = (await send()) || { ...sent, missing: [] };
  }
  return sent && { ...sent, unfilled };
}

async function tryForm(cdp, url, opener, index, marker, collectionAt, deadline) {
  const tab = await Tab.open(cdp, url, Math.min(Date.now() + FORM_MS, deadline), collectionAt);
  try {
    if (opener !== null) {
      await tab.run(`open(${opener})`);
      await sleep(100);
      await tab.settle();
    }
    const { forms } = (await tab.run("counts()")) || {};
    if (!(index < forms)) return { forms: forms || 0, result: null, blocked: tab.blocked };
    const result = await submitForm(tab, index, marker, collectionAt);
    if (!result || result.status < 200 || result.status >= 300) return { forms, result, blocked: tab.blocked };
    const until = Math.min(Date.now() + SHOW_MS, tab.end);
    while (!(result.shown = await tab.run(`shows(${JSON.stringify(marker)})`)) && Date.now() < until) await sleep(100);
    // Only a page that shows the record once loaded again was out of date; any other one may not list it.
    if (!result.shown) result.shown_after_reload = (await tab.reload()) && await tab.run(`shows(${JSON.stringify(marker)})`);
    return { forms, result, blocked: tab.blocked };
  } finally {
    await tab.close();
  }
}

// ``screens``: [{route, url}]. Each result goes to ``record`` as it is known; true when some form was left out.
export async function tryForms({ cdp, screens, collectionAt, deadline, record }) {
  let count = 0;
  let left = false;
  for (const { route, url } of screens) {
    let probe;
    const attempt = async (opener, index) => {
      count += 1;
      const { forms, result, blocked } = await tryForm(cdp, url, opener, index, `formcheck${count}`, collectionAt, deadline);
      if (blocked || !result) left = true;
      if (result) record({ route, form_id: `${opener ?? "visible"}:${index}`, ...result });
      return forms;
    };
    try {
      if (Date.now() + FORM_MS > deadline) return true;
      probe = await Tab.open(cdp, url, Math.min(Date.now() + FORM_MS, deadline), collectionAt);
      const { forms = 0, openers = 0, uncertain = false } = (await probe.run("counts()")) || {};
      await probe.close();
      if (probe.blocked || uncertain || forms > MAX_FORMS || openers > MAX_OPENERS) left = true;
      if (!probe.quiet) { left = true; continue; }
      for (let index = 0; index < Math.min(forms, MAX_FORMS); index += 1) {
        if (Date.now() + FORM_MS > deadline) return true;
        await attempt(null, index);
      }
      for (let opener = 0; opener < Math.min(openers, MAX_OPENERS); opener += 1) {
        if (Date.now() + FORM_MS > deadline) return true;
        await attempt(opener, forms);
      }
    } catch {
      // This screen's forms stay unjudged: a page the check cannot drive says nothing about the app.
      left = true;
      await probe?.close().catch(() => {});
    }
  }
  return left;
}
