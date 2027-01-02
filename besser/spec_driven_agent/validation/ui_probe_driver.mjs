// Opens each screen of a built web frontend in a headless Chromium and records what loading it did.
//
// Run by ui_probe.py inside the run sandbox: `node ui_probe_driver.mjs <config.json>`. Node 22's
// standard library only (the global WebSocket speaks the DevTools protocol), so nothing is
// installed and no browser is downloaded. It boots the app's backend, serves the build output
// under its base path as the delivered app's server does (cfg.serving: the paths it forwards to
// the backend, nginx's way, and index.html for any other path the build does not hold; when the
// delivery is unknown, index.html for page navigations and the backend for any other path), opens
// every screen in a fresh tab and prints the report so far, prefixed with MARKER, after each screen.
// Then it submits the screens' create forms (ui_probe_forms.mjs), in a browser context of their own.
// In an app with BESSER's accounts (cfg.backend.sign_in) all of that is done signed in, after one look at
// the first screen as somebody who is not.

import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import net from "node:net";
import path from "node:path";

import { tryForms } from "./ui_probe_forms.mjs";

const MARKER = "BESSER_SCREEN_REPORT:";
const QUIET_MS = 500;
const RECHECK_MS = 250;
// How long a page that is still empty once idle is looked at again: a late first render.
const LATE_RENDER_MS = 3000;
// A phone's window, and how long a page gets to settle in it: a script can redraw it for the new width.
const PHONE = { width: 390, height: 844, deviceScaleFactor: 1, mobile: false };
const PHONE_SETTLE_MS = 100;
const PHONE_RECHECK_MS = 400;
// A page that hangs or opens a dialog when its window changes is not waited for as long as a load is.
const PHONE_ANSWER_MS = 2000;
// The browser's start is given at least this long, and then whatever the check has left that still
// leaves one screen its time: on a loaded machine a start has taken more than 30 seconds.
const BROWSER_START_MS = 30000;
const MAX_TEXT = 400;
const MAX_REQUESTS = 40;
const MAX_CALLS = 60;
const MAX_MESSAGES = 10;
const MAX_LOG = 200000;
const PROXY_HEADER = "x-besser-screen-proxied";
// On index.html served for a path the build does not hold and the delivered server does not forward.
const FALLBACK_HEADER = "x-besser-screen-fallback";
const DATA_REQUESTS = new Set(["Fetch", "XHR", "EventSource"]);
const MIME = {
  ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript",
  ".css": "text/css", ".json": "application/json", ".map": "application/json",
  ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
  ".gif": "image/gif", ".webp": "image/webp", ".ico": "image/x-icon", ".txt": "text/plain",
  ".woff": "font/woff", ".woff2": "font/woff2", ".ttf": "font/ttf", ".wasm": "application/wasm",
  ".webmanifest": "application/manifest+json",
};
// What the page shows: text or a visible control anywhere in the body (a portal renders
// outside the app's root), React Router's default error page, the links, and which of the
// configured texts appear in the page text or in a form control's value or options.
const RENDERED_JS = (markers) => `(() => {
  const body = document.body;
  if (!body) return { rendered: false, links: [], found: [] };
  const text = (body.innerText || "").trim();
  const media = body.querySelector("img,svg,canvas,video,input,button,select,textarea,iframe,table");
  const lines = text.split("\\n").map((line) => line.trim()).filter(Boolean);
  const at = lines.indexOf("Unexpected Application Error!");
  const values = Array.from(document.querySelectorAll("input,textarea,select"), (field) =>
    field.tagName === "SELECT" ? Array.from(field.options, (option) => option.text + " " + option.value).join(" ")
      : field.value || "");
  const lower = (text + " " + values.join(" ")).toLowerCase();
  return {
    rendered: text.length > 0 || media !== null,
    error_page: at >= 0 ? (lines[at + 1] || "") : null,
    links: Array.from(document.querySelectorAll("a[href]"), (a) => a.href).slice(0, 200),
    found: ${JSON.stringify(markers)}.filter((marker) => lower.includes(marker)),
  };
})()`;

// The controls whose larger part lies right of the window's edge. Not meant: one in a box of its own that scrolls
// sideways (a wide table's; an area with the page's h1 is the page itself, which scrolls only by accident), and
// one put outside on purpose, a closed drawer or a carousel's next slide: placed outside a box that cuts it off
// (the page itself too), or marked as not there (inert, aria-hidden, invisible). The left edge is not looked at.
const OFF_SCREEN_JS = `(() => {
  const width = document.documentElement.clientWidth;
  const shown = (el) => el.checkVisibility({ opacityProperty: true, visibilityProperty: true })
    && !el.closest("[inert], [aria-hidden=true]");
  const outside = (el) => {
    let placed = false;
    for (let box = el; box && box !== document.body; box = box.parentElement) {
      const style = getComputedStyle(box);
      const { left, right } = box.getBoundingClientRect();
      if (box !== el && style.overflowX !== "visible" && right <= width + 1
        && (/auto|scroll/.test(style.overflowX) ? !box.matches("main") && !box.querySelector("h1") : placed)) return false;
      if (style.position === "fixed") return left < width - 1;
      placed ||= style.position === "absolute" || style.transform !== "none";
    }
    return !(placed && [document.body, document.documentElement]
      .some((root) => /hidden|clip/.test(getComputedStyle(root).overflowX)));
  };
  const name = (el) => [el.getAttribute("aria-label"), el.labels?.[0]?.innerText, el.innerText, el.title,
    el.placeholder, el.name, el.type === "submit" && el.value, el.tagName.toLowerCase()]
    .map((text) => (text || "").trim().replace(/\\s+/g, " ")).find(Boolean).slice(0, 40);
  const off = Array.from(document.querySelectorAll("a[href], button, input, select, textarea, [role=button]"))
    .filter((el) => {
      const box = el.getBoundingClientRect();
      return box.width > 1 && box.height > 1 && (box.left + box.right) / 2 > width && shown(el) && outside(el);
    });
  return { controls: [...new Set(off.map(name))].slice(0, 20),
    wider: Math.max(0, document.documentElement.scrollWidth - width) };
})()`;

const cfg = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
// The check ends at the time of day its launcher set (cfg.deadline_at_ms), so a process that starts
// late has that much less time and still reports before it is stopped from outside. What is left is
// kept between 0 and cfg.total_ms: a clock that was set meanwhile neither extends the check nor
// makes its time negative. A config without that time of day counts cfg.total_ms from this start.
const startedAt = Date.now();
const endsAt = Number.isFinite(cfg.deadline_at_ms) ? cfg.deadline_at_ms : startedAt + cfg.total_ms;
const left = Math.min(cfg.total_ms, Math.max(0, endsAt - startedAt));
const deadline = startedAt + left;
const lateSeconds = Math.max(0, Math.round((startedAt - (endsAt - cfg.total_ms)) / 1000));
const startedLate = `the check's process started ${lateSeconds} s after it was launched`;
const children = [];
const report = { backend: null, screens: [], unvisited: [], forms: [], forms_cut: false, forms_ms: 0, timed_out: false, error: null };
let backendLog = "";
let browserProcess = null;
let finished = false;
let submitting = false;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const cut = (text) => String(text ?? "").slice(0, MAX_TEXT);

function emit() {
  // ASCII only: the parent decodes this with the platform's locale encoding.
  const line = JSON.stringify(report).replace(/[\u007f-\uffff]/g,
    (c) => "\\u" + c.charCodeAt(0).toString(16).padStart(4, "0"));
  process.stdout.write(MARKER + line + "\n");
}

function finish(code = 0) {
  if (!finished) {
    finished = true;
    emit();
  }
  for (const child of children) {
    try { child.kill("SIGKILL"); } catch { /* already gone */ }
  }
  process.exit(code);
}

setTimeout(() => {
  // Once the forms are being submitted, every screen was read.
  if (submitting) report.forms_cut = true;
  else report.timed_out = true;
  finish();
}, left + 2000).unref();

function portFree(port) {
  return new Promise((resolve) => {
    const server = net.createServer();
    server.once("error", () => resolve(false));
    server.listen(port, "127.0.0.1", () => server.close(() => resolve(true)));
  });
}

function answers(port, readyPath) {
  return new Promise((resolve) => {
    const request = http.get({ host: "127.0.0.1", port, path: readyPath, timeout: 2000 }, (response) => {
      response.resume();
      resolve(true);
    });
    request.on("error", () => resolve(false));
    request.on("timeout", () => { request.destroy(); resolve(false); });
  });
}

async function startBackend(backend) {
  if (!(await portFree(backend.port))) return { status: "port_in_use", port: backend.port };
  const child = spawn(backend.argv[0], backend.argv.slice(1), {
    cwd: backend.cwd, env: { ...process.env, ...backend.env }, stdio: ["ignore", "pipe", "pipe"],
  });
  children.push(child);
  let exited = null;
  const keep = (data) => { backendLog = (backendLog + data).slice(-MAX_LOG); };
  child.stdout.on("data", keep);
  child.stderr.on("data", keep);
  child.on("exit", (code) => { exited = code ?? "signal"; });
  child.on("error", (error) => { exited = String(error); });
  const until = Math.min(Date.now() + backend.boot_ms, deadline);
  while (Date.now() < until) {
    if (exited !== null) return { status: "exited", port: backend.port, log: cut(backendLog.slice(-MAX_TEXT)) };
    if (await answers(backend.port, backend.ready_path)) return { status: "up", port: backend.port };
    await sleep(200);
  }
  return { status: "timeout", port: backend.port, log: cut(backendLog.slice(-MAX_TEXT)) };
}

// The routes the backend declares ("GET /order/{order_id}"); none when it serves no OpenAPI document.
async function declaredRoutes(backend) {
  try {
    const answer = await fetch(`http://127.0.0.1:${backend.port}${backend.ready_path}`,
      { signal: AbortSignal.timeout(10000) });
    return Object.entries((await answer.json()).paths)
      .flatMap(([route, item]) => Object.keys(item).map((method) => `${method.toUpperCase()} ${route}`));
  } catch {
    return [];
  }
}

// A session in an app with BESSER's accounts. The create probe's records come with this account; without them it is made
// here, as the first one. null when the app lets neither in.
async function signIn(backend) {
  for (const step of ["/auth/sign-in", "/auth/sign-up"]) {
    try {
      const answer = await fetch(`http://127.0.0.1:${backend.port}${step}`, { method: "POST",
        headers: { "content-type": "application/json" }, body: JSON.stringify(backend.sign_in),
        signal: AbortSignal.timeout(10000) });
      const { access_token: token, expires_at } = answer.ok ? await answer.json() : {};
      if (token) return { token, expires_at };
    } catch { /* not signed in: the report says so */ }
  }
  return null;
}

// Passes everything both ways between ``socket`` and a port of this machine.
function tunnel(socket, port) {
  const upstream = net.connect(port, "127.0.0.1");
  socket.pipe(upstream).pipe(socket);
  socket.on("error", () => upstream.destroy());
  upstream.on("error", () => socket.destroy());
}

// The bundle may name several local API addresses (a build-time one and a fallback): each
// free one forwards to the backend. Returns the ports that lead to it: a busy one is another program's.
async function forward(ports, backendPort) {
  const bound = [backendPort];
  for (const port of ports) {
    if (port === backendPort || !(await portFree(port))) continue;
    const server = net.createServer((socket) => tunnel(socket, backendPort));
    await new Promise((resolve) => {
      server.once("error", resolve);
      server.listen(port, "127.0.0.1", () => { bound.push(port); resolve(); });
    });
  }
  return bound;
}

// Whether the API lists each record created before the backend started: its list route must return
// the record's text, to whoever the screens are opened as, for one to be able to show it.
function listed(port, seed, session) {
  return new Promise((resolve) => {
    const request = http.get({ host: "127.0.0.1", port, path: seed.path, timeout: 10000,
      headers: { accept: "application/json", ...(session && { authorization: `Bearer ${session.token}` }) } }, (response) => {
      let body = "";
      response.on("data", (chunk) => { body = (body + chunk).slice(0, 2000000); });
      response.on("end", () => {
        const text = body.toLowerCase();
        resolve({ status: response.statusCode, listed: seed.texts.some((marker) => text.includes(marker)) });
      });
    });
    request.on("error", () => resolve({ status: null, listed: false }));
    request.on("timeout", () => { request.destroy(); resolve({ status: null, listed: false }); });
  });
}

function sendFile(response, file, headers = {}) {
  fs.readFile(file, (error, body) => {
    if (error) {
      response.writeHead(404);
      response.end();
      return;
    }
    response.writeHead(200, { ...headers, "content-type": MIME[path.extname(file).toLowerCase()] || "application/octet-stream" });
    response.end(body);
  });
}

// The delivered server's location for a path, as nginx picks it: an exact one, else the longest prefix.
function forwardedBy(pathname, locations) {
  let best = null;
  for (const location of locations) {
    if (location.exact ? pathname === location.path : pathname.startsWith(location.path)) {
      if (location.exact) return location;
      if (!best || location.path.length > best.path.length) best = location;
    }
  }
  return best;
}

// ``host``: the Host the backend sees; the delivered nginx passes the browser's own
// (proxy_set_header Host $http_host), so a redirect of the backend stays on the web app's address.
// ``mark``: the PROXY_HEADER value; "dev" when no delivered server is known and the path went to
// the backend as Vite's dev proxy would send it.
function proxy(request, response, backendPort, upstreamPath = request.url, host = `127.0.0.1:${backendPort}`,
  mark = "1") {
  const refuse = () => {
    if (!response.headersSent) response.writeHead(502, { [PROXY_HEADER]: "unreachable" });
    response.end();
  };
  if (!backendPort) {
    request.resume();
    refuse();
    return;
  }
  const upstream = http.request({
    host: "127.0.0.1", port: backendPort, method: request.method, path: upstreamPath,
    headers: { ...request.headers, host },
  }, (answer) => {
    response.writeHead(answer.statusCode, { ...answer.headers, [PROXY_HEADER]: mark });
    answer.pipe(response);
  });
  upstream.on("error", refuse);
  request.pipe(upstream);
}

function staticServer(site, base, backendPort, serving) {
  const root = path.resolve(site);
  const fileAt = (pathname) => {
    const file = path.resolve(root, "." + pathname);
    if (file !== root && !file.startsWith(root + path.sep)) return null;
    try { return fs.statSync(file).isFile() ? file : null; } catch { return null; }
  };
  return http.createServer((request, response) => {
    const url = new URL(request.url, "http://localhost");
    let pathname = url.pathname;
    try { pathname = decodeURIComponent(pathname); } catch { /* keep it encoded */ }
    const location = serving.known ? forwardedBy(url.pathname, serving.locations) : null;
    if (location) {
      // nginx's proxy_pass with a URI replaces the part of the path the location matched.
      const upstream = location.uri === null ? request.url
        : location.uri + url.pathname.slice(location.path.length) + url.search;
      proxy(request, response, backendPort, upstream, request.headers.host);
      return;
    }
    // A build made for a base path (`vite build --base /app/`) asks for its files under it.
    const file = (pathname.startsWith(base) && fileAt(pathname.slice(base.length - 1))) || fileAt(pathname);
    if (file) {
      sendFile(response, file);
      return;
    }
    if (serving.known) {
      // try_files $uri /index.html: index.html for GET and HEAD; another method on a file is a 405.
      if (request.method === "GET" || request.method === "HEAD") {
        sendFile(response, path.join(root, "index.html"), { [FALLBACK_HEADER]: "1" });
      } else {
        request.resume();
        response.writeHead(405, { [FALLBACK_HEADER]: "1" });
        response.end();
      }
      return;
    }
    const navigation = request.headers["sec-fetch-mode"] === "navigate"
      || (request.headers.accept || "").includes("text/html");
    if (request.method === "GET" && navigation) {
      sendFile(response, path.join(root, "index.html"));
      return;
    }
    proxy(request, response, backendPort, request.url, undefined, "dev");
  });
}

// The proxy every request of the forms' browser context goes through, whichever tab, window or worker sends
// it: one to ``ports`` on this machine passes, any other is dropped. So is a service worker's script.
async function formGate(ports) {
  const gate = { passed: 0 };
  const allowed = (address) => {
    const url = URL.canParse(address) ? new URL(address) : null;
    return url && isLocal(url) && ports.includes(Number(url.port)) ? url : null;
  };
  const server = http.createServer((request, response) => {
    const url = allowed(request.url);
    if (!url || request.headers["service-worker"]) {
      request.socket.destroy();
      return;
    }
    gate.passed += 1;
    proxy(request, response, Number(url.port), url.pathname + url.search, url.host);
  });
  // A WebSocket asks for a connection to its server ("localhost:8000") and speaks through that.
  server.on("connect", (request, socket) => {
    const url = allowed(`http://${request.url}`);
    if (!url) {
      socket.destroy();
      return;
    }
    socket.write("HTTP/1.1 200 Connection Established\r\n\r\n");
    tunnel(socket, Number(url.port));
  });
  gate.address = `http://127.0.0.1:${await listen(server)}`;
  return gate;
}

function listen(server) {
  return new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => resolve(server.address().port));
  });
}

async function launchBrowser() {
  const args = [
    "--headless", "--remote-debugging-port=0", `--user-data-dir=${cfg.profile}`,
    "--no-first-run", "--no-default-browser-check", "--disable-extensions",
    "--disable-background-networking", "--disable-component-update", "--disable-sync",
    "--disable-default-apps", "--mute-audio", "--no-proxy-server",
    // WebGL in software: the headless shell has no GPU to give it otherwise.
    "--enable-unsafe-swiftshader",
    // The deployed frontend and API origins are unknown here, so CORS is not judged.
    "--disable-web-security",
    // Same result with or without a network: nothing outside this machine is reached.
    "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost, EXCLUDE *.localhost, EXCLUDE 127.0.0.1",
    // WebRTC sends UDP past the forms' proxy: the headless shell knows the first name, a full browser the second.
    "--force-webrtc-ip-handling-policy=disable_non_proxied_udp", "--webrtc-ip-handling-policy=disable_non_proxied_udp",
    "--window-size=1280,800", ...cfg.browser_args, "about:blank",
  ];
  const child = spawn(cfg.browser, args, { stdio: ["ignore", "ignore", "pipe"] });
  children.push(child);
  browserProcess = child;
  let stderr = "";
  let exited = null;
  child.stderr.on("data", (data) => { stderr = (stderr + data).slice(-8000); });
  child.on("exit", (code) => { exited = code ?? "signal"; });
  child.on("error", (error) => { exited = String(error); });
  const portFile = path.join(cfg.profile, "DevToolsActivePort");
  const started = Date.now();
  const until = Math.min(Math.max(started + BROWSER_START_MS, deadline - cfg.screen_ms), deadline);
  while (Date.now() < until) {
    const found = /DevTools listening on (ws:\/\/\S+)/.exec(stderr);
    if (found) return found[1];
    const lines = fs.existsSync(portFile) ? fs.readFileSync(portFile, "utf8").split(/\r?\n/) : [];
    if (lines.length >= 2 && lines[0] && lines[1]) return `ws://127.0.0.1:${lines[0]}${lines[1]}`;
    if (exited !== null) throw new Error(`the browser exited at startup: ${cut(stderr.trim().split("\n").pop())}`);
    await sleep(100);
  }
  // The seconds tell a start that had its time (30 or more) from a check whose earlier steps left it less.
  throw new Error(`the browser did not open its DevTools endpoint in ${Math.round((Date.now() - started) / 1000)} s`);
}

class Cdp {
  constructor(socket) {
    this.socket = socket;
    this.next = 0;
    this.pending = new Map();
    this.listeners = new Set();
    socket.onmessage = (event) => {
      const message = JSON.parse(typeof event.data === "string" ? event.data : Buffer.from(event.data).toString());
      if (message.id === undefined) {
        for (const listener of this.listeners) listener(message);
        return;
      }
      const waiter = this.pending.get(message.id);
      if (!waiter) return;
      this.pending.delete(message.id);
      if (message.error) waiter.reject(new Error(message.error.message));
      else waiter.resolve(message.result);
    };
    socket.onclose = () => {
      for (const waiter of this.pending.values()) waiter.reject(new Error("the browser connection closed"));
      this.pending.clear();
    };
  }

  send(method, params = {}, sessionId = undefined, timeoutMs = 10000) {
    const id = ++this.next;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`${method} did not answer in time`));
      }, timeoutMs);
      this.pending.set(id, {
        resolve: (value) => { clearTimeout(timer); resolve(value); },
        reject: (error) => { clearTimeout(timer); reject(error); },
      });
      this.socket.send(JSON.stringify(sessionId ? { id, method, params, sessionId } : { id, method, params }));
    });
  }
}

function connect(url) {
  return new Promise((resolve, reject) => {
    const socket = new WebSocket(url);
    socket.onopen = () => resolve(socket);
    socket.onerror = () => reject(new Error("could not connect to the browser"));
  });
}

function header(headers, name) {
  for (const [key, value] of Object.entries(headers || {})) if (key.toLowerCase() === name) return value;
  return undefined;
}

function isLocal(url) {
  try {
    const host = new URL(url).hostname;
    return ["localhost", "127.0.0.1"].includes(host) || host.endsWith(".localhost");
  } catch {
    return false;
  }
}

function shownPath(url) {
  try {
    const parsed = new URL(url);
    return parsed.pathname + parsed.search;
  } catch {
    return cut(url);
  }
}

// ``prepare``: a script that runs in the page before its own ("" for none).
async function visit(cdp, url, ownPorts, prepare) {
  const screen = {
    url, exceptions: [], console_errors: [], requests: [], calls: [], rendered: null, error_page: null,
    found: [], idle: false, loaded: false, ms: 0, links: [], error: null, request_count: 0, backend_log: "",
    // Data requests the delivered server answered with index.html; requests that reached the backend.
    fallbacks: [], routed: 0, dev_proxied: [],
    // The page in a phone's window: how many pixels wider than it, and the controls beyond its edge;
    // unanswered when it was opened there and gave no answer in time.
    phone: null, phone_ms: 0, phone_unanswered: false,
  };
  const started = Date.now();
  const logFrom = backendLog.length;
  const sent = new Map();
  const inflight = new Set();
  let last = Date.now();
  let sessionId = null;
  const own = (requestUrl, headers) => header(headers, PROXY_HEADER) !== undefined
    || (isLocal(requestUrl) && ownPorts.has(new URL(requestUrl).port));
  const note = (list, item, limit) => { if (list.length < limit) list.push(item); };
  const listener = (message) => {
    if (message.sessionId !== sessionId) return;
    const p = message.params || {};
    switch (message.method) {
      case "Network.requestWillBeSent":
        if (!p.redirectResponse) screen.request_count += 1;
        sent.set(p.requestId, { method: p.request.method, url: p.request.url, type: p.type || "" });
        if (p.type !== "EventSource") inflight.add(p.requestId);
        last = Date.now();
        break;
      case "Network.responseReceived": {
        const status = p.response.status;
        const request = sent.get(p.requestId) || { method: "GET", type: p.type || "" };
        if (header(p.response.headers, FALLBACK_HEADER) !== undefined) {
          // A screen's own page load is the fallback working; a data request got a page, not data.
          if (DATA_REQUESTS.has(request.type || p.type)) {
            note(screen.fallbacks, { method: request.method, path: shownPath(p.response.url), status }, MAX_CALLS);
          }
          break;
        }
        const isOwn = own(p.response.url, p.response.headers);
        const dev = header(p.response.headers, PROXY_HEADER) === "dev";
        const data = DATA_REQUESTS.has(request.type || p.type);
        // A missing image or font the check itself sent to the backend is not the app reaching it.
        if (isOwn && (data || !dev)) screen.routed += 1;
        if (dev && data) {
          note(screen.dev_proxied, { method: request.method, path: shownPath(p.response.url) }, MAX_CALLS);
        }
        const unreachable = header(p.response.headers, PROXY_HEADER) === "unreachable";
        if (isOwn && !unreachable) {
          note(screen.calls, { method: request.method, path: shownPath(p.response.url), status }, MAX_CALLS);
        }
        if (status >= 400) {
          note(screen.requests, {
            method: request.method, url: cut(p.response.url), type: request.type, status, own: isOwn, unreachable,
          }, MAX_REQUESTS);
        }
        break;
      }
      case "Network.loadingFinished":
        inflight.delete(p.requestId);
        last = Date.now();
        break;
      case "Network.loadingFailed": {
        inflight.delete(p.requestId);
        last = Date.now();
        const request = sent.get(p.requestId);
        if (request && own(request.url)) screen.routed += 1;
        if (request && !p.canceled) {
          note(screen.requests, {
            method: request.method, url: cut(request.url), type: request.type, error: cut(p.errorText),
            own: own(request.url), unreachable: isLocal(request.url) && own(request.url),
          }, MAX_REQUESTS);
        }
        break;
      }
      case "Runtime.exceptionThrown": {
        const details = p.exceptionDetails || {};
        note(screen.exceptions, {
          text: cut(details.exception?.description || details.exception?.value || details.text),
          promise: /in promise/i.test(details.text || ""),
          url: cut(details.url || details.stackTrace?.callFrames?.[0]?.url || ""),
        }, MAX_MESSAGES);
        break;
      }
      case "Runtime.consoleAPICalled":
        if (p.type === "error" || p.type === "assert") {
          note(screen.console_errors, cut((p.args || []).map((a) => a.value ?? a.description ?? "").join(" ")),
            MAX_MESSAGES);
        }
        break;
      case "Log.entryAdded":
        if (p.entry.level === "error" && p.entry.source !== "network") {
          note(screen.console_errors, cut(p.entry.text), MAX_MESSAGES);
        }
        break;
      case "Page.loadEventFired":
        screen.loaded = true;
        last = Date.now();
        break;
      default:
        break;
    }
  };
  cdp.listeners.add(listener);
  let targetId = null;
  let browserContextId;
  const end = Math.min(started + cfg.screen_ms, deadline - 1000);
  const look = async () => {
    const evaluated = await cdp.send("Runtime.evaluate",
      { expression: RENDERED_JS(cfg.markers), returnByValue: true }, sessionId);
    const value = evaluated.result?.value || {};
    screen.rendered = value.rendered === true;
    screen.error_page = value.error_page ?? null;
    screen.links = value.links || [];
    screen.found = value.found || [];
  };
  const lookAtPhoneWidth = async () => {
    const from = Date.now();
    await cdp.send("Emulation.setDeviceMetricsOverride", PHONE, sessionId, PHONE_ANSWER_MS);
    for (const wait of [PHONE_SETTLE_MS, PHONE_RECHECK_MS]) {
      if (Date.now() + wait >= end) break;
      await sleep(wait);
      const evaluated = await cdp.send("Runtime.evaluate", { expression: OFF_SCREEN_JS, returnByValue: true }, sessionId,
        PHONE_ANSWER_MS);
      screen.phone = evaluated.result?.value ?? null;
      if (!screen.phone?.controls.length) break; // only a page with something to report is looked at twice
    }
    screen.phone_ms = Date.now() - from;
  };
  try {
    // A profile of its own: what a page stores (also when its window changes) is not there for the next one.
    ({ browserContextId } = await cdp.send("Target.createBrowserContext"));
    ({ targetId } = await cdp.send("Target.createTarget", { url: "about:blank", browserContextId }));
    ({ sessionId } = await cdp.send("Target.attachToTarget", { targetId, flatten: true }));
    for (const domain of ["Runtime", "Network", "Page", "Log"]) await cdp.send(`${domain}.enable`, {}, sessionId);
    if (prepare) await cdp.send("Page.addScriptToEvaluateOnNewDocument", { source: prepare }, sessionId);
    const navigation = await cdp.send("Page.navigate", { url }, sessionId);
    if (navigation.errorText) screen.error = cut(navigation.errorText);
    while (Date.now() < end) {
      if (screen.loaded && inflight.size === 0 && Date.now() - last >= QUIET_MS) {
        screen.idle = true;
        break;
      }
      await sleep(50);
    }
    await look();
    // A first render can come later than the network goes quiet (a timer, a lazy chunk):
    // look again while the page is still empty, for a few seconds.
    const lateEnd = Math.min(end, Date.now() + LATE_RENDER_MS);
    while (!screen.rendered && Date.now() + RECHECK_MS < lateEnd) {
      await sleep(RECHECK_MS);
      await look();
    }
    // Last, and no longer listening: what the other width makes the page do is not what loading it did.
    cdp.listeners.delete(listener);
    if (screen.rendered && screen.error_page === null) {
      await lookAtPhoneWidth().catch(() => { screen.phone_unanswered = true; });
    }
  } catch (error) {
    screen.error = cut(error.message);
  } finally {
    cdp.listeners.delete(listener);
    if (targetId) await cdp.send("Target.closeTarget", { targetId }).catch(() => {});
    if (browserContextId) await cdp.send("Target.disposeBrowserContext", { browserContextId }).catch(() => {});
    screen.ms = Date.now() - started;
    screen.backend_log = backendLog.slice(logFrom).slice(-2000);
  }
  return screen;
}

function routeOf(link, origin) {
  let url;
  try { url = new URL(link); } catch { return null; }
  if (url.origin !== origin) return null;
  let route = url.pathname;
  if (cfg.hash) {
    if (!url.hash.startsWith("#/")) return null;
    route = url.hash.slice(1).split("?")[0];
  } else if (cfg.prefix) {
    if (route !== cfg.prefix && !route.startsWith(cfg.prefix + "/")) return null;
    route = route.slice(cfg.prefix.length);
  }
  if (/\.[A-Za-z0-9]{1,8}$/.test(route)) return null; // a file, not a screen
  route = route.replace(/\/+$/, "") || "/";
  return route;
}

async function main() {
  if (typeof WebSocket === "undefined") throw new Error("this Node.js has no WebSocket client (Node 22 or later is needed)");
  if (left <= 0) throw new Error(`no time was left: ${startedLate}`);
  let backendPort = null;
  let backendPorts = [];
  let session = null;
  if (cfg.backend) {
    report.backend = await startBackend(cfg.backend);
    if (report.backend.status === "port_in_use") return;
    if (report.backend.status === "up") {
      backendPort = cfg.backend.port;
      backendPorts = await forward(cfg.own_ports, backendPort);
      report.backend.routes = await declaredRoutes(cfg.backend);
      if (cfg.backend.sign_in) {
        session = await signIn(cfg.backend);
        report.backend.signed_in = session !== null;
      }
      report.backend.seeded = {};
      for (const seed of cfg.backend.seed || []) {
        report.backend.seeded[seed.entity] = await listed(backendPort, seed, session);
      }
    }
  }
  if (Date.now() >= deadline) {
    // Said as it is, not as a browser that "did not open its DevTools endpoint in 0 s".
    const seconds = Math.round((Date.now() - startedAt) / 1000);
    const boot = report.backend ? ` and the backend ${backendPort ? "took" : "had not started after"} ${seconds} s` : "";
    throw new Error(`no time was left to start the browser: ${startedLate}${boot}`);
  }
  const server = staticServer(cfg.site, cfg.base, backendPort, cfg.serving);
  const port = await listen(server);
  // The name a user opens the app under: code can tell its own machine by it.
  const origin = `http://localhost:${port}`;
  const ownPorts = new Set(cfg.own_ports.map(String));
  const cdp = new Cdp(await connect(await launchBrowser()));
  const patterns = cfg.route_patterns.map((source) => new RegExp(source));
  const queue = [...cfg.routes];
  const seen = new Set(queue);
  const address = (route) => origin
    + ((cfg.hash ? `${cfg.prefix}/#${route}` : cfg.prefix + (route === "/" && cfg.prefix ? "" : route)) || "/");
  // Where src/accounts/session.ts of the app keeps it. A frame of another origin does not get it.
  const prepare = session ? `if (location.origin === ${JSON.stringify(origin)}) try {
    localStorage.setItem("besser.session", ${JSON.stringify(JSON.stringify(session))});
  } catch {}` : "";
  if (session && queue.length) {
    const { links, ...screen } = await visit(cdp, address(queue[0]), ownPorts, "");
    report.screens.push({ ...screen, route: queue[0], signed_out: true });
    emit();
  }
  while (queue.length && report.screens.length < cfg.max_screens + Number(session !== null)) {
    if (Date.now() >= deadline - 2000) {
      report.timed_out = true;
      break;
    }
    const route = queue.shift();
    const screen = await visit(cdp, address(route), ownPorts, prepare);
    Object.assign(screen, { route, signed_in: session !== null });
    for (const link of screen.links) {
      const next = routeOf(link, origin);
      if (next && !seen.has(next) && (!patterns.length || patterns.some((p) => p.test(next)))) {
        seen.add(next);
        queue.push(next);
      }
    }
    delete screen.links;
    report.screens.push(screen);
    report.unvisited = [...queue];
    emit(); // what was observed so far survives the run being stopped
  }
  report.unvisited = queue;
  if (backendPort) {
    // Last, because it adds records. Whatever happens here leaves what the screens showed as it is.
    submitting = true;
    const formPorts = [port, ...backendPorts], formsFrom = Date.now();
    report.forms_cut = await formGate(formPorts).then((gate) => tryForms({
      cdp, gate, deadline: Math.min(deadline - 2000, Date.now() + cfg.forms_ms),
      screens: report.screens.filter((screen) => screen.rendered && !screen.signed_out), prepare,
      record: (form) => { report.forms.push(form); emit(); },
      backend: { log: () => backendLog, routes: report.backend.routes },
    })).catch(() => true);
    report.forms_ms = Date.now() - formsFrom;
  }
  await cdp.send("Browser.close", {}, undefined, 3000).catch(() => {});
  // Let it release its profile before the parent deletes it.
  await new Promise((resolve) => {
    if (browserProcess.exitCode !== null || browserProcess.signalCode !== null) resolve();
    browserProcess.once("exit", resolve);
    setTimeout(resolve, 5000);
  });
  server.close();
}

main().then(() => finish(0), (error) => {
  report.error = cut(error?.message || error);
  finish(0);
});
