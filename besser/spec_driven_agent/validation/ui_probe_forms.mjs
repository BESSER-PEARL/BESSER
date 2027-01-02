// Fills in and submits the create forms of the screens ui_probe_driver.mjs opened, and records what
// the backend answered and whether the page then showed the new record.
//
// Only controls labelled as creating something are touched. All of it happens in one browser context
// whose requests reach the check's own servers or nothing (the driver's formGate). A form is judged by
// the POSTs its submit caused; when they do not settle whether it saved, or a refusal can be about the
// values used here and not the form, it counts as left out: a warning can make the agent change the form.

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
  const text = (el) => (el.tagName === "INPUT" ? el.value : el.innerText.trim())
    || el.querySelector("svg title")?.textContent || "";
  const labels = (el) => [el.getAttribute("aria-label"), el.getAttribute("title"), text(el)].filter(Boolean);
  const label = (el) => labels(el).join(" ");
  // An id is read as words too: "searchForm", "search_form".
  const excluded = (text) => /\b(search|log\s*in|sign\s*in|filter|delete|remove|destroy|edit|update|cancel|reset)(e?s)?\b/i
    .test(text.replace(/([a-z])(?=[A-Z])|_/g, "$1 "));
  // A sign may come first, "+ Add book", or the name an icon font draws as an icon, "person_addNew guest".
  const creates = (words) => [words, words.replace(/^[a-z][a-z0-9_]*(?=[A-Z])/, "")]
    .some((part) => !excluded(part) && /^\W*(create|add|new|save\s+new)\b/i.test(part));
  const withoutIcons = (el) => Array.from(el.querySelectorAll("[class*=icon i], [class*=symbol i]"))
    .map((icon) => icon.innerText || "").filter((name) => /^[a-z][a-z0-9_]*$/.test(name))
    .reduce((words, name) => words.replace(name, " "), text(el));
  // One of its labels is enough: a tooltip can say something else than the text. All count before it is pressed.
  const creator = (el) => [...labels(el), withoutIcons(el)].some(creates);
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
  // What a form or a button is, to find it again in a fresh tab: a saved record can add others before it.
  const nameOf = (f) => [f.getAttribute("aria-label"), ...labels(submitOf(f))].join("|");
  const keyOf = (f) => [nameOf(f), ...fieldsOf(f).filter((el) => !["checkbox", "radio"].includes(el.type))
    .map((el) => el.type + ":" + el.name)].join("|");
  const openerKey = (el) => [el.getAttribute("href"), ...labels(el)].join("|");
  // The form under test, also after its page drew it again.
  const held = () => {
    const all = forms(), same = all.filter((f) => nameOf(f) === window.besserName);
    return all.includes(window.besserForm) ? window.besserForm : same.length === 1 ? same[0] : undefined;
  };
  // Something a user can choose with that the check does not use: a picker, stars, chips, a card.
  const chooser = (el) => {
    const button = el.closest("button"), words = button && label(button);
    return seen(el) && !el.closest("input, select, textarea, label, a")
      && !(button && (button.type === "submit" && button.form || excluded(words) || creator(button)
        || /^\W*(close|back|clear|help)\b/i.test(words)))
      && (el.matches("button, [role], [tabindex], [onclick]") || getComputedStyle(el).cursor === "pointer");
  };
  const otherControls = (f) => Array.from(f.elements).some((el) => el.type === "hidden" && !el.value)
    || Array.from(f.querySelectorAll("*")).some(chooser);
  // Of these, one that can give a value, whatever its label: no message, no group, no "x" that closes something.
  const PASSIVE = "[role=alert], [role=status], [role=group], [role=radiogroup], [role=list], [role=listitem], "
    + "[role=presentation], [role=none], [role=note], [role=heading], [role=region], [role=separator]";
  const unused = (f) => Array.from(f.querySelectorAll("*")).some((el) => {
    const button = el.closest("button");
    return chooser(el) && !(button && /^(x|\u00d7|\u2715|\u2716)$/i.test(label(button)))
      && (!el.matches(PASSIVE) || getComputedStyle(el).cursor === "pointer");
  });
  // The dialog a form is in: marked as one, or a box over the page without the button that opened it.
  const dialogOf = (f) => {
    for (let at = f; at; at = at.parentElement) {
      if (at.matches("dialog, [role=dialog], [role=alertdialog], [aria-modal=true]") || (window.besserOpener
        && getComputedStyle(at).position === "fixed" && !at.contains(window.besserOpener))) return at;
    }
    return null;
  };
  // Whether some of the form is not on the screen yet: a later step, a closed section.
  const laterParts = (f) => f.querySelector("details:not([open])") !== null
    || Array.from(f.elements).some((el) => (/^(INPUT|SELECT|TEXTAREA)$/.test(el.tagName) && !seen(el) && !el.value
        && !["hidden", "file"].includes(el.type))
      || (el.type === "button" && seen(el) && /\b(next|continue|more|step|advanced|details)\b/i.test(label(el))));
  // The label of a field that is tied to none: what stands right before it, or a label beside it or its box.
  const beside = (el) => {
    for (let at = el; at && at !== el.form; at = at.parentElement) {
      const near = [at.previousElementSibling, at.nextElementSibling].find((other) => other?.matches("label"))
        || (at === el && at.previousElementSibling);
      if (near) return [near.innerText || ""];
    }
    return [];
  };
  const about = (el) => [...["name", "id", "placeholder", "aria-label"].map((key) => el.getAttribute(key) || ""),
    ...(el.labels?.length || !el.form ? Array.from(el.labels || []).map((words) => words.innerText) : beside(el))];
  const buttons = () => Array.from(document.querySelectorAll("button, [role=button], a")).filter(seen).map(label);
  // The page's texts outside forms and buttons.
  const texts = () => {
    const found = new Set(), walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    while (walker.nextNode()) {
      const el = walker.currentNode.parentElement, words = walker.currentNode.data.trim();
      if (words && !el.closest("form, button, script, style") && seen(el)) found.add(words);
    }
    return found;
  };
  const set = (el, value) => {
    const owner = { INPUT: HTMLInputElement, SELECT: HTMLSelectElement, TEXTAREA: HTMLTextAreaElement }[el.tagName];
    Object.getOwnPropertyDescriptor(owner.prototype, "value").set.call(el, value);
    el.dispatchEvent(new Event("input", { bubbles: true }));
    el.dispatchEvent(new Event("change", { bubbles: true }));
  };
  const number = (el, wanted) => String(Math.max(el.min === "" ? -Infinity : Number(el.min),
    Math.min(wanted, el.max === "" ? Infinity : Number(el.max))));
  const within = (el, value) => el.min && value < el.min ? el.min : el.max && value > el.max ? el.max : value;
  // nth: how many days, hours, months or weeks later than the first field of its type.
  const valueFor = (el, marker, nth) => {
    const two = (n) => String(n).padStart(2, "0");
    switch (el.type) {
      case "number": case "range": return number(el, Number(marker) || 1);
      case "date": return within(el, "2030-01-" + two(15 + nth));
      case "datetime-local": return within(el, "2030-01-" + two(15 + nth) + "T10:00");
      case "time": return within(el, two(10 + nth) + ":00");
      case "month": return within(el, "2030-" + two(1 + nth));
      case "week": return within(el, "2030-W" + two(3 + nth));
      case "email": return marker + "@example.com";
      case "url": return "https://example.com/" + marker;
      case "tel": return "+352" + marker.replace(/\D/g, "").padStart(6, "0");
      case "color": return "#336699";
      default: return el.maxLength > 0 ? marker.slice(-el.maxLength) : marker;
    }
  };
  return {
    // "other": something may create a record and is not tried.
    look: () => ({ forms: forms().map(keyOf), openers: openers().map(openerKey),
      other: creators().length > openers().length || visible().some((f) => kind(f) === "unclear") }),
    remember: () => { window.besserTexts = texts(); },
    open: (key) => {
      const opener = openers().find((el) => openerKey(el) === key);
      window.besserOpener = opener;
      opener?.click();
      return Boolean(opener);
    },
    // The form with this key, or the first one the pressed button opened.
    take: (key) => {
      const form = forms().find((f) => key === null || keyOf(f) === key);
      window.besserForm = form;
      window.besserName = form && nameOf(form);
      return Boolean(form);
    },
    // again: the second try, with the other end of what can be chosen and later dates first.
    // Returns "empty": the number of fields still without a value (a field kind it cannot fill counts as one),
    // and what tells a value the form never asks for from one it asks for in a way not used here.
    fill: (marker, again) => {
      const form = held();
      if (!form) return null;
      window.besserSize ??= document.getElementsByTagName("*").length;
      for (const el of fieldsOf(form)) {
        if (el.type === "checkbox") { if (!el.checked) el.click(); continue; }
        if (el.type === "radio") {
          if (!fieldsOf(form).some((o) => o.type === "radio" && o.name === el.name && o.checked)) el.click();
          continue;
        }
        if (el.type === "file") continue;
        if (el.tagName === "SELECT") {
          const option = Array.from(el.options).filter((o) => o.value !== "" && !o.disabled).at(again ? -1 : 0);
          if (option && !Array.from(el.selectedOptions).some((o) => o.value !== "")) set(el, option.value);
          continue;
        }
        const alike = fieldsOf(form).filter((o) => o.type === el.type), at = alike.indexOf(el);
        if (!el.value) set(el, valueFor(el, marker, (again ? alike.length - 1 - at : at) % 9));
      }
      // With the ones it does not touch: read-only, disabled, or a file input hidden behind its label.
      // And a text that asks for a date or a format, such as DD/MM/YYYY, and got the check's own.
      const format = /\b(date|time|dd|mm|yyyy|hh)\b|\d[/:.-]\d/i;
      const empty = Array.from(form.elements).filter((el) => /^(INPUT|SELECT|TEXTAREA)$/.test(el.tagName)
        && (!el.value || (el.type === "text" && el.value.includes(marker) && format.test(about(el).join(" "))))
        && !["checkbox", "radio", "hidden", "submit", "button", "reset", "image"].includes(el.type)
        && (seen(el) || el.type === "file")).length;
      const labelled = Array.from(form.elements).flatMap(about).join(" ");
      return {
        empty: empty + Array.from(form.querySelectorAll("*")).filter((el) => /-(?!icon)/.test(el.localName) || el.matches(
          "canvas, iframe, [role=combobox], [role=listbox], [contenteditable=true], [aria-haspopup=listbox], "
          + "[aria-haspopup=dialog]")).length,
        values: fieldsOf(form).map((el) => el.value),
        words: form.innerText + " " + labelled,
        labelled,
        // What the form says outside its buttons.
        text: Array.from(form.querySelectorAll("button")).reduce((all, el) => all.replace(el.innerText, " "), form.innerText),
        // The fields of the page that belong to no form.
        beside: Array.from(document.querySelectorAll("input, select, textarea")).filter((el) => !el.form && seen(el))
          .flatMap(about).join(" "),
        // The page's text when a record can be chosen on it, such as the project a task belongs to.
        around: Array.from(document.querySelectorAll("body *")).some((el) => !el.closest("form, nav") && chooser(el))
          ? document.body.innerText : "",
        // Suggestions that came up while typing count as another control.
        other: otherControls(form) || document.getElementsByTagName("*").length > window.besserSize,
        unused: unused(form),
        later: laterParts(form),
      };
    },
    // The fields outside the form under test.
    elsewhere: () => Array.from(document.querySelectorAll("input, select, textarea"))
      .filter((el) => seen(el) && el.form !== held()).length,
    extras: () => extras(held()).length,
    extra: (at) => extras(held())[at]?.click(),
    submit: () => {
      const form = held();
      if (!form || !form.checkValidity() || submitOf(form).disabled) return false;
      window.besserSent = true;
      window.besserButtons = new Set(buttons());
      window.besserDialog = dialogOf(form);
      submitOf(form).click();
      return true;
    },
    shows: (marker) => (document.body.innerText || "").toLowerCase().includes(marker),
    // When the last timer the save set has run and had a moment to act.
    due: () => (window.besserDue || 0) + 500,
    // Whether what stood on the page before the save still does, and nothing refreshes it later than is waited here:
    // a timer, a button that came with the save ("Saved. [Done]"), or closing the form's dialog.
    lasts: () => {
      const now = texts();
      return Boolean(window.besserTexts) && !window.besserTimer && [...window.besserTexts].every((words) => now.has(words))
        && buttons().every((words) => window.besserButtons.has(words))
        && !(window.besserDialog && seen(window.besserDialog));
    },
  };
})()`;

// Runs before the page's own scripts: whether it set a timer, which can be what refreshes a list, that ends
// after SHOW_MS. One the save set is waited for: it can refresh the list or only close a message.
const WATCH_TIMERS = `for (const name of ["setInterval", "setTimeout"]) {
  const set = window[name];
  window[name] = (run, ms, ...rest) => {
    if (ms > 1000 && ms < 30000 && name === "setTimeout" && window.besserSent) {
      window.besserDue = Math.max(window.besserDue || 0, Date.now() + ms);
    } else if (ms > ${SHOW_MS} && (name === "setInterval" || ms < 30000)) window.besserTimer = true;
    return set.call(window, run, ms, ...rest);
  };
}`;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Whether a request's stack, followed back through promises and timers, starts at Tab.run("submit(...)").
const fromSubmit = (stack) => Boolean(stack)
  && (stack.callFrames.some((frame) => frame.url === "besser-submit") || fromSubmit(stack.parent));

// One tab of the forms' context: evaluates in the page, waits for its network to go quiet and keeps
// the POSTs a submit caused.
class Tab {
  static async open(cdp, gate, browserContextId, url, prepare, end) {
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
      await tab.send("Page.addScriptToEvaluateOnNewDocument", { source: `${WATCH_TIMERS}\n${prepare}` });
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
      } else if (p.redirectResponse && p.request.method !== "POST" && this.posts.has(p.requestId)) {
        this.posts.get(p.requestId).status = p.redirectResponse.status; // the page after the save is not the save
      }
    } else if (method === "Network.responseReceived") {
      const post = this.posts.get(p.requestId);
      if (post) post.status ??= p.response.status;
    } else if (method === "Network.loadingFinished" || method === "Network.loadingFailed") {
      this.last = Date.now();
      this.inflight.delete(p.requestId);
    } else if (method === "Network.webSocketCreated") {
      this.sockets.add(p.requestId); // while it is not connected
    } else if (method === "Network.webSocketHandshakeResponseReceived") {
      if (p.response.status === 101) this.sockets.delete(p.requestId);
    } else if (method === "Network.webSocketClosed") {
      this.sockets.add(p.requestId);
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

// Whether the page can get ``name`` ("author_id", "startDate") in a way the check does not use.
function asked(name, form) {
  const split = (text) => text.replace(/([a-z])(?=[A-Z])/g, "$1 ").toLowerCase().split(/[^\p{L}\d]+/u);
  const words = split(name).filter((word) => word && word !== "id" && word !== "ids").map((word) => word.replace(/s$/, ""));
  const holds = (text) => words.length > 0 && words.every((word) => split(text).join(" ").includes(word));
  // The page takes the last ones from the signed-in user.
  return form.later || (form.other && holds(form.words)) || (holds(form.text) && !holds(form.labelled)) || holds(form.beside)
    || (/(_i|I)ds?$/.test(name) && holds(form.around))
    || words.some((word) => /^(user|owner|creator|created|account|tenant|session|token|login|authentication)$/.test(word));
}

// Whether code that ends where a key follows, ``return body``, can hold what the request sent: a variable or a part of
// one, or request.json(). Not an attribute (os.environ, self.rates), settings, or what another call answered.
function requestData(code) {
  const of = code.replace(/(\[[^[\]\n]*\])+$/, "");
  return /\brequest\.(json|form)\(\)\)?$/.test(of)
    || (/(^|[^\w.])[a-z_]\w*$/.test(of) && !/(environ|env|config|settings)$/.test(of));
}

// Whether an error the backend printed is one of its code, whatever the form sends: ``text`` does not name a value of
// the form, a record that was not found (None) or something the check did not use.
function codeError(name, text, form, log) {
  const said = text.toLowerCase();
  // The check's own database is SQLite; another one takes a text as a date.
  if (/None|SQLite \w+ type only accepts/.test(text)
    || form.values.some((value) => value.length > 2 && said.includes(value.toLowerCase()))) return false;
  const column = /NOT NULL constraint failed: \w+\.(\w+)/.exec(text)?.[1];
  if (column) return !form.unused && !asked(column, { ...form, other: true });
  const names = text.replace(/type object '\w+'|'\w+' object/g, "").matchAll(/'(\w+)'/g);
  if (Array.from(names).some(([, word]) => asked(word, form))) return false;
  // A key the code names itself, body["title"], and not one it was sent.
  if (name === "KeyError") return !form.unused && ['"', "'"].some((quote) => log.split(`[${text.replaceAll("'", quote)}]`)
    .slice(0, -1).some(requestData));
  return /^(Name|UnboundLocal|Attribute|Type|NotImplemented)Error$/.test(name)
    || /\(builtins\.(Attribute|Type)Error\)|no such column|has no column/.test(text);
}

// Whether the backend has a POST route for this path, which a server in front of it can have made longer.
function declared(path, routes) {
  const parts = (text) => text.split("/").filter(Boolean), sent = parts(path);
  return routes.some((route) => {
    const [method, template] = route.split(" "), wanted = parts(template), from = sent.length - wanted.length;
    return method === "POST" && from >= 0 && wanted.some((part) => !part.startsWith("{"))
      && wanted.every((part, at) => part.startsWith("{") || part === sent[from + at]);
  });
}

// Why a refusal is the fault of the form or the backend: {missing: the body fields the request did not have}.
// null when it can come from the values used here: a duplicate, a rule, a login, a service that is not there.
function fault(status, body, form, log, path, routes) {
  const certain = { missing: [] };
  if (status === 500) {
    // The last line of each traceback; without one, only the answer says what went wrong.
    const errors = Array.from(log.matchAll(/^(?: *\| )?(?:\w+\.)*([A-Z]\w*[a-z]\w*)(?:: (.*))?$/gm))
      .filter(([, name]) => !name.endsWith("Group"));
    return (errors.length ? errors : [["", "", body.split("[SQL")[0]]])
      .every(([, name, text = ""]) => codeError(name, text, form, log)) ? certain : null;
  }
  if (status === 404 || status === 405) { // no such route, as opposed to "Coupon not found"
    return /^\s*(<|$)|cannot post|"(not found|method not allowed)"|(page|route|endpoint) not found/i.test(body)
      && (status === 405 || (routes.length > 0 && !declared(path, routes))) ? certain : null;
  }
  if (status === 415) return certain;
  if (status !== 400 && status !== 422) return null;
  let errors;
  try { errors = JSON.parse(body).detail; } catch { /* not JSON */ }
  if (!Array.isArray(errors)) return null; // in the app's own words, which can be about anything
  // FastAPI: a field that is not there or has another type; its other errors are about a value. A page sends null or
  // nothing for a number or a date it could not read.
  const typed = (input) => /^$|NaN|Invalid/i.test(input)
    || form.values.some((value) => value === input || (value.length > 2 && input.includes(value)));
  const wrong = errors.filter(({ type = "", loc = [], input }) => ["body", "query"].includes(loc[0])
    && (/(^|\.)missing$|^json_invalid$|^string_type$/.test(type) || (/_type$/.test(type) && input !== null)
      || (/_parsing$/.test(type) && !typed(String(input))))
    // A control the check did not use can give what is not there, whatever the form calls it.
    && !(form.unused && (/(^|\.)missing$/.test(type) || input === null))
    && !asked(String(loc.slice(1).findLast((part) => typeof part === "string") ?? ""), form));
  return wrong.length ? { missing: wrong.filter((e) => /(^|\.)missing$/.test(e.type) && e.loc.length === 2 && e.loc[0] === "body")
    .map((e) => String(e.loc[1])) } : null;
}

// Fill in and submit the form once; what its save came to, or null when that is not certain. ``path``: the save to
// look for among several requests, otherwise the first one. ``doubt``: the refusal can come from the values.
async function submitForm(tab, marker, { log, routes }, path) {
  const fill = () => tab.run(`fill("${marker}", ${/^\d/.test(marker)})`);
  await fill();
  await tab.settle(); // a field can depend on another one's value, and suggestions can come up
  const form = await fill();
  tab.posts.clear();
  const before = log();
  if (!(await tab.run("submit()")) || !(await tab.settle())) return null;
  const answered = [...tab.posts.values()].filter((post) => post.status)
    .map((post) => ({ ...post, path: new URL(post.url).pathname }));
  const refused = answered.filter((post) => post.status >= 400);
  if (!answered.length || (refused.length && (form.empty || refused.length < answered.length))) return null;
  const { id, status, path: to } = answered.find((post) => post.path === path) || answered[0];
  if (status < 400) return { path: to, status, missing: [] };
  const { body = "", base64Encoded } = await tab.send("Network.getResponseBody", { requestId: id }).catch(() => ({ body: "?" }));
  // The traceback of a 500 can arrive after its answer.
  for (let waits = 0; status === 500 && waits < 10 && log() === before; waits += 1) await sleep(100);
  const wrote = log();
  const why = fault(status, base64Encoded ? atob(body) : body, form,
    wrote.startsWith(before) ? wrote.slice(before.length) : wrote.slice(-4000), to, routes);
  return { path: to, status, missing: why?.missing || [], doubt: !why };
}

// Try the form ``key`` of the page, or the one the button ``opener`` opens; null when it could not be judged.
async function tryForm(tab, opener, key, marker, backend) {
  await tab.run("remember()");
  if (opener !== null) {
    if (!(await tab.run(`open(${JSON.stringify(opener)})`))) return null;
    await tab.settle();
  }
  if (!(await tab.run(`take(${JSON.stringify(key)})`))) return null;
  let result = await submitForm(tab, marker, backend);
  // A missing part can sit behind a button of the form ("add a line").
  const extras = result?.status >= 400 ? Math.min(await tab.run("extras()"), MAX_EXTRAS) : 0;
  for (let at = 0; at < extras && result.status >= 400; at += 1) {
    const fields = await tab.run("elsewhere()");
    await tab.run(`extra(${at})`);
    await tab.settle();
    // The part can be in another form, which the button opened and which is left alone.
    const moved = await tab.run("elsewhere()") !== fields;
    // The form can save the added part first.
    const again = await submitForm(tab, marker, backend, result.path);
    if (again?.path === result.path) result = again;
    else if (result.status < 500 || tab.posts.size) result.doubt = true;
    if (moved && result.status >= 400 && result.status < 500) result.doubt = true;
  }
  if (!result || result.status >= 400) return result;
  const shows = () => tab.run(`shows("${marker}")`);
  let until = Date.now() + SHOW_MS;
  while (!(result.shown = await shows()) && Date.now() < tab.end) {
    // A request that still runs, or a timer of the save, can be what brings the record.
    until = Math.max(until, await tab.run("due()"), tab.inflight.size ? Date.now() + QUIET_MS : 0);
    if (Date.now() >= until) break;
    await sleep(100);
  }
  if (!result.shown) {
    // A WebSocket that is not connected here may be what tells the page of a new record.
    const judged = !tab.sockets.size && !tab.inflight.size && await tab.run("lasts()");
    if (!(await tab.reload())) return null;
    // Only a page that shows the record once loaded again was out of date; any other one may not list it.
    result.shown_after_reload = await shows();
    if (result.shown_after_reload && !judged) return null;
  }
  return result;
}

// ``screens``: [{route, url}]. ``prepare``: a script to run in each page before its own. ``backend``: {log(): what it printed, routes: ["POST /book/"]}. Each result goes to
// ``record`` as it is known; true when some form was left out, "screens" when only screens were not looked at.
export async function tryForms({ cdp, gate, screens, prepare, deadline, record, backend }) {
  const { browserContextId } = await cdp.send("Target.createBrowserContext",
    { proxyServer: gate.address, proxyBypassList: "<-loopback>" }); // loopback too, which a browser leaves out itself
  await cdp.send("Browser.setDownloadBehavior", { behavior: "deny", browserContextId });
  // ``use`` on a fresh tab of the screen; null when the page cannot be driven, which says nothing about the app.
  const onTab = async (url, use, ms = FORM_MS) => {
    let tab;
    try {
      tab = await Tab.open(cdp, gate, browserContextId, url, prepare, Math.min(Date.now() + ms, deadline));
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
    if (Date.now() + FORM_MS > deadline) return left || "screens";
    const look = async (tab) => ({ quiet: tab.quiet, ...await tab.run("look()") });
    const seen = { forms: [], openers: [], other: true, ...await onTab(url, look, idle ? FORM_MS : LOOK_MS) };
    // The same form once per row or card is one form.
    const forms = [...new Set(seen.forms)].slice(0, MAX_FORMS), openers = [...new Set(seen.openers)].slice(0, MAX_OPENERS);
    if (seen.other || forms.length < seen.forms.length || openers.length < seen.openers.length
      || (!seen.quiet && forms.length + openers.length > 0)) left = true;
    const tries = !seen.quiet ? [] : [...forms.map((key, at) => [null, key, `visible:${at}`]),
      ...openers.map((key, at) => [key, null, `${at}:0`])];
    for (const [opener, key, form_id] of tries) {
      if (Date.now() + FORM_MS > deadline) return true;
      number += 1;
      const submit = (marker) => onTab(url, (tab) => tab.quiet ? tryForm(tab, opener, key, marker, backend) : null);
      let result = await submit(`formcheck${number}`);
      // It can be the values that were refused (a number already taken, text for digits): once more, with others.
      if (result?.status >= 400) {
        const again = await submit(String(7310000 + number));
        // Without a second result it can have saved this time.
        result = again && { ...again, doubt: again.status >= 400 && (again.doubt || result.doubt) };
      }
      if (!result || result.doubt) {
        left = true;
        continue;
      }
      delete result.doubt;
      record({ route, form_id, ...result });
    }
  }
  return left;
}
