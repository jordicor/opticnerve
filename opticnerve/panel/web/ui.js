// Shared pieces of the panel: talking to the engine, words, building the page, sheets, the PIN pad.

import { LANGUAGES } from "./i18n.js";

const SVG = "http://www.w3.org/2000/svg";

export const session = {
  brand: { product: "opticnerve", theme: null, languages: ["es", "en"] },
  me: null,
  language: "en",
  vars: {},
};

// ---------- Words ----------

export function setLanguage(language) {
  session.language = LANGUAGES[language] ? language : "en";
  document.documentElement.lang = session.language;
}

export function t(key, vars = {}) {
  const words = LANGUAGES[session.language] || LANGUAGES.en;
  const text = key in words ? words[key] : LANGUAGES.en[key] ?? key;
  if (typeof text !== "string") return text;
  const all = { ...session.vars, ...vars };
  return text.replace(/\{(\w+)\}/g, (match, name) => (name in all ? String(all[name]) : match));
}

// ---------- Building the page ----------

// h("div", {class: "card", onclick: fn, "aria-label": "x"}, child, "text", [more])
export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [name, value] of Object.entries(attrs || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (name.startsWith("on") && typeof value === "function") {
      el.addEventListener(name.slice(2).toLowerCase(), value);
    } else if (name === "class") {
      el.className = value;
    } else if (name === "text") {
      el.textContent = value;
    } else if (name === "value") {
      el.value = value;
    } else if (name === "checked" || name === "disabled" || name === "hidden") {
      el[name] = Boolean(value);
    } else {
      el.setAttribute(name, value === true ? "" : String(value));
    }
  }
  append(el, children);
  return el;
}

function append(el, children) {
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
}

export function icon(name, extra = "") {
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("class", `icon ${extra}`.trim());
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(SVG, "use");
  use.setAttribute("href", `#i-${name}`);
  svg.append(use);
  return svg;
}

// Build an SVG drawing from a tiny description: [tag, attrs, ...children].
export function drawing(viewBox, parts, cls = "") {
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("viewBox", viewBox);
  svg.setAttribute("aria-hidden", "true");
  if (cls) svg.setAttribute("class", cls);
  const build = ([tag, attrs, ...children]) => {
    const node = document.createElementNS(SVG, tag);
    for (const [name, value] of Object.entries(attrs || {})) node.setAttribute(name, value);
    for (const child of children) node.append(build(child));
    return node;
  };
  for (const part of parts) svg.append(build(part));
  return svg;
}

// The pet's face: its eyes tell the mode.
export function face(mode, big = false) {
  const art = drawing("0 0 64 64", [
    ["ellipse", { class: "eye", cx: 22, cy: 30, rx: 5, ry: 7 }],
    ["ellipse", { class: "eye", cx: 42, cy: 30, rx: 5, ry: 7 }],
    ["path", { class: "lid", d: "M16 31q6 5 12 0" }],
    ["path", { class: "lid", d: "M36 31q6 5 12 0" }],
    ["circle", { class: "cheek", cx: 13, cy: 41, r: 4 }],
    ["circle", { class: "cheek", cx: 51, cy: 41, r: 4 }],
  ]);
  return h("div", { class: `face face--${mode}${big ? " face--big" : ""}`, "aria-hidden": "true" }, art);
}

export function clear(el) {
  while (el.firstChild) el.firstChild.remove();
}

// ---------- Toasts ----------

let toastTimer = 0;
export function toast(message, error = false) {
  document.querySelector(".toast")?.remove();
  clearTimeout(toastTimer);
  const el = h("div", { class: `toast${error ? " toast--error" : ""}`, role: "status", text: message });
  document.body.append(el);
  toastTimer = setTimeout(() => el.remove(), error ? 4200 : 2600);
}

export function errorText(error) {
  if (error instanceof ApiError) {
    if (error.code === "network") return t("error.network");
    if (error.code === "pin_locked") return t("pin.locked");
    return t(`error.${error.code}`);
  }
  return t("error.network");
}

export function showError(error) {
  if (error instanceof ApiError && error.code === "cancelled") return;
  console.error(error);
  toast(errorText(error), true);
}

// ---------- Sheets ----------

// Opens a bottom sheet (a centered card on large screens). build(close) returns its content.
export function sheet(build, { onClose } = {}) {
  const previous = document.activeElement;
  let closed = false;
  const close = () => {
    if (closed) return;
    closed = true;
    scrim.remove();
    document.removeEventListener("keydown", onKey);
    previous?.focus?.();
    onClose?.();
  };
  const onKey = (event) => {
    if (event.key === "Escape") close();
  };
  const body = h("div", { class: "sheet", role: "dialog", "aria-modal": "true" }, h("div", { class: "sheet__grip" }));
  const scrim = h("div", {
    class: "scrim",
    onclick: (event) => {
      if (event.target === scrim) close();
    },
  }, body);
  append(body, [build(close)]);
  document.body.append(scrim);
  document.addEventListener("keydown", onKey);
  body.querySelector("input, button:not(.keypad button)")?.focus({ preventScroll: true });
  return close;
}

export function confirmSheet({ title, lead, confirm, danger = false }) {
  return new Promise((resolve) => {
    let answer = false;
    sheet(
      (close) => [
        h("h2", { class: "sheet__title", text: title }),
        lead ? h("p", { class: "sheet__lead", text: lead }) : null,
        h(
          "div",
          { class: "sheet__actions" },
          h("button", { class: "button button--quiet", text: t("common.cancel"), onclick: close }),
          h("button", {
            class: `button${danger ? " button--danger" : ""}`,
            text: confirm,
            onclick: () => {
              answer = true;
              close();
            },
          }),
        ),
      ],
      { onClose: () => resolve(answer) },
    );
  });
}

// ---------- The owner's PIN ----------

// A number pad in a sheet. submit(digits, pad) resolves true to close it, or false to stay: pad.fail(text) shakes
// and starts again, pad.ask(title, lead) asks for another number in the same sheet.
export function keypadSheet({ title, lead, submit, onClose }) {
  let digits = "";
  let busy = false;
  const heading = h("h2", { class: "sheet__title", text: title });
  const intro = h("p", { class: "sheet__lead", text: lead });
  const dots = h("div", { class: "pin-dots", "aria-hidden": "true" });
  const message = h("div", { class: "pin-message", role: "alert" });
  const paint = () => {
    clear(dots);
    const shown = Math.max(4, digits.length);
    for (let i = 0; i < shown; i += 1) dots.append(h("i", { class: i < digits.length ? "on" : "" }));
  };
  const pad = {
    fail(text) {
      digits = "";
      paint();
      dots.classList.remove("pin-dots--shake");
      void dots.offsetWidth;
      dots.classList.add("pin-dots--shake");
      message.textContent = text;
    },
    ask(nextTitle, nextLead) {
      digits = "";
      paint();
      heading.textContent = nextTitle;
      intro.textContent = nextLead;
      message.textContent = "";
    },
  };
  const press = (digit) => {
    if (digits.length >= PIN_MAX) return;
    digits += digit;
    message.textContent = "";
    paint();
  };
  const back = () => {
    digits = digits.slice(0, -1);
    paint();
  };
  let close = () => {};
  const send = async () => {
    if (busy || digits.length < PIN_MIN) return;
    busy = true;
    try {
      if (await submit(digits, pad)) close();
    } finally {
      busy = false;
    }
  };
  const onKey = (event) => {
    if (/^[0-9]$/.test(event.key)) press(event.key);
    else if (event.key === "Backspace") back();
    else if (event.key === "Enter") send();
  };
  document.addEventListener("keydown", onKey);
  paint();
  close = sheet(
    () => [
      heading,
      intro,
      dots,
      message,
      h(
        "div",
        { class: "keypad" },
        ["1", "2", "3", "4", "5", "6", "7", "8", "9"].map((digit) => h("button", { type: "button", text: digit, onclick: () => press(digit) })),
        h("button", { type: "button", class: "keypad__ghost", text: t("pin.delete"), onclick: back }),
        h("button", { type: "button", text: "0", onclick: () => press("0") }),
        h("button", { type: "button", class: "keypad__ghost", "aria-label": t("common.ok"), onclick: send }, icon("check")),
      ),
    ],
    {
      onClose: () => {
        document.removeEventListener("keydown", onKey);
        onClose?.();
      },
    },
  );
  return close;
}

// The engine's limits for the owner's PIN.
export const PIN_MIN = 4;
export const PIN_MAX = 8;

let pinPromise = null;

// Asks for the PIN and unlocks the sensitive calls; resolves once unlocked, rejects if cancelled.
export function askPin() {
  if (pinPromise) return pinPromise;
  pinPromise = new Promise((resolve, reject) => {
    let unlocked = false;
    keypadSheet({
      title: t("pin.title"),
      lead: t("pin.lead"),
      submit: async (digits, pad) => {
        try {
          const { unlocked_until } = await call("pin_unlock", { pin: digits }, { retryPin: false });
          session.me.pin.unlocked_until = unlocked_until;
          unlocked = true;
          return true;
        } catch (error) {
          pad.fail(error instanceof ApiError && error.code === "pin_wrong" ? t("pin.wrong", { tries: error.data.tries_left ?? "?" }) : errorText(error));
          return false;
        }
      },
      onClose: () => {
        pinPromise = null;
        if (unlocked) resolve();
        else reject(new ApiError("cancelled"));
      },
    });
  });
  return pinPromise;
}

// ---------- The engine's API ----------

export class ApiError extends Error {
  constructor(code, data = {}) {
    super(data.message || code);
    this.code = code;
    this.data = data;
  }
}

export const events = new EventTarget();

// The device's token lives in this origin's storage and travels in a header, never in a cookie (a host's
// cookies also reach its other ports).
const TOKEN = "panel-token";

async function request(url, options) {
  let response;
  const token = localStorage.getItem(TOKEN);
  const headers = { ...options.headers, ...(token ? { Authorization: `Bearer ${token}` } : {}) };
  try {
    response = await fetch(url, { credentials: "omit", cache: "no-store", ...options, headers });
  } catch {
    throw new ApiError("network");
  }
  if (response.ok) return response;
  let data = {};
  try {
    data = (await response.json()).error || {};
  } catch {
    data = {};
  }
  const code = data.code || (response.status >= 500 ? "unavailable" : "invalid");
  // A used or mistyped pairing code is not this device being revoked: its own token stays.
  if (code === "not_paired" && url !== "/api/pair") {
    localStorage.removeItem(TOKEN);
    events.dispatchEvent(new Event("unpaired"));
  }
  throw new ApiError(code, data);
}

export async function call(method, params = {}, { retryPin = true } = {}) {
  try {
    const response = await request(`/api/call/${method}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Panel": "1" },
      body: JSON.stringify(params),
    });
    return (await response.json()).result;
  } catch (error) {
    if (retryPin && error instanceof ApiError && error.code === "pin_required") {
      await askPin();
      return call(method, params, { retryPin: false });
    }
    throw error;
  }
}

export async function fetchBlob(path) {
  const response = await request(path, { headers: { "X-Panel": "1" } });
  return response.blob();
}

export async function upload(path, blob) {
  const response = await request(path, {
    method: "POST",
    headers: { "Content-Type": blob.type || "application/octet-stream", "X-Panel": "1" },
    body: blob,
  });
  return (await response.json()).result;
}

export async function brand() {
  const response = await request("/api/brand", { headers: { "X-Panel": "1" } });
  return response.json();
}

export async function pair(code) {
  const response = await request("/api/pair", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Panel": "1" },
    body: JSON.stringify({ code }),
  });
  const paired = await response.json();
  localStorage.setItem(TOKEN, paired.token);
  return paired.result;
}

// ---------- Times (shown in the place's own time, as the engine wrote them) ----------

export function clock(iso) {
  return iso ? iso.slice(11, 16) : "";
}

export function dayOf(iso) {
  return iso ? iso.slice(0, 10) : "";
}

function dateFromDay(day) {
  const [year, month, date] = day.split("-").map(Number);
  return new Date(year, month - 1, date, 12);
}

// Monday is 0, as in the routine.
export function weekday(day) {
  return (dateFromDay(day).getDay() + 6) % 7;
}

export function longDay(day) {
  const date = dateFromDay(day);
  const name = t("days.long")[(date.getDay() + 6) % 7];
  const month = t("months.long")[date.getMonth()];
  return session.language === "es" ? `${name} ${date.getDate()} de ${month}` : `${name}, ${month} ${date.getDate()}`;
}

export function shiftDay(day, delta) {
  const date = dateFromDay(day);
  date.setDate(date.getDate() + delta);
  const pad = (n) => String(n).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
}

// The place's day now: the engine's own clock when it sent one, else this device's.
export function placeToday(state) {
  if (state?.now) return dayOf(state.now);
  const now = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  return `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`;
}

export function ago(iso) {
  if (!iso) return t("common.never");
  const minutes = Math.round((Date.now() - new Date(iso).getTime()) / 60000);
  if (minutes < 2) return t("common.now");
  if (minutes < 60) return t("common.minutesAgo", { n: minutes });
  if (minutes < 48 * 60) return t("common.hoursAgo", { n: Math.round(minutes / 60) });
  return t("common.daysAgo", { n: Math.round(minutes / 1440) });
}

// ---------- Small widgets ----------

export function switchRow({ label, hint, checked, disabled, onchange }) {
  const input = h("input", { type: "checkbox", class: "switch", checked, disabled, role: "switch" });
  input.addEventListener("change", () => onchange(input.checked, input));
  const text = h("div", { class: "list__text" }, h("div", { class: "list__label", text: label }), hint ? h("div", { class: "list__hint", text: hint }) : null);
  return h("label", { class: "list__item" }, text, input);
}

export function stepper(value, min, max, onchange) {
  const output = h("output", { text: value });
  const set = (next) => {
    value = Math.max(min, Math.min(max, next));
    output.textContent = value;
    onchange(value);
  };
  return h(
    "div",
    { class: "stepper" },
    h("button", { type: "button", "aria-label": "−", text: "−", onclick: () => set(value - 1) }),
    output,
    h("button", { type: "button", "aria-label": "+", text: "+", onclick: () => set(value + 1) }),
  );
}

export function segmented(options, value, onchange) {
  const buttons = options.map(([key, label]) =>
    h("button", {
      type: "button",
      text: label,
      "aria-pressed": String(key === value),
      onclick: () => {
        for (const other of buttons) other.setAttribute("aria-pressed", String(other === button(key)));
        onchange(key);
      },
    }),
  );
  const button = (key) => buttons[options.findIndex(([k]) => k === key)];
  return h("div", { class: "segmented", role: "group" }, buttons);
}

export function avatarClass(name) {
  let sum = 0;
  for (const char of name) sum = (sum + char.codePointAt(0)) % 997;
  return `avatar avatar--${sum % 6}`;
}
