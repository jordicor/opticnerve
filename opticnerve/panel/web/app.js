// The panel's shell: first visit and pairing, the tabs, and switching between sections.

import { ApiError, brand, call, clear, events, face, h, icon, pair, session, setLanguage, t } from "./ui.js";
import * as home from "./home.js";
import * as today from "./today.js";
import * as play from "./play.js";
import * as routine from "./routine.js";
import * as family from "./family.js";
import * as settings from "./settings.js";

const SECTIONS = [
  { id: "home", icon: "home", view: home, everyone: true },
  { id: "today", icon: "today", view: today, everyone: true },
  { id: "play", icon: "play", view: play, everyone: true },
  { id: "routine", icon: "routine", view: routine, everyone: false },
  { id: "family", icon: "family", view: family, everyone: true },
  { id: "settings", icon: "settings", view: settings, everyone: false },
];

const root = document.getElementById("app");
let current = null;
let nav = null;
let main = null;

function allowed(section) {
  return section.everyone || session.me?.viewer.role === "owner";
}

function sectionFromHash() {
  const id = location.hash.replace(/^#\/?/, "") || "home";
  const section = SECTIONS.find((item) => item.id === id);
  return section && allowed(section) ? section : SECTIONS[0];
}

export function navigate(id) {
  location.hash = `#/${id}`;
}

function show() {
  if (!session.me) return;
  const section = sectionFromHash();
  current?.stop?.();
  current = null;
  clear(main);
  for (const item of nav.querySelectorAll(".nav__item")) {
    item.setAttribute("aria-current", item.dataset.id === section.id ? "page" : "false");
  }
  window.scrollTo(0, 0);
  current = section.view.render({ navigate });
  main.append(current.el);
}

function shell() {
  clear(root);
  nav = h(
    "nav",
    { class: "nav", "aria-label": session.vars.pet },
    SECTIONS.filter(allowed).map((section) =>
      h(
        "a",
        { class: `nav__item nav__item--${section.id}`, href: `#/${section.id}`, "data-id": section.id },
        icon(section.icon),
        h("span", { text: t(`nav.${section.id}`) }),
      ),
    ),
  );
  main = h("main");
  root.append(main, nav);
  show();
}

function applyBrand() {
  const theme = session.brand.theme;
  if (theme) {
    document.documentElement.style.setProperty("--accent", theme.accent);
    document.documentElement.style.setProperty("--accent-ink", theme.accent_ink);
  }
}

function welcome(...children) {
  current?.stop?.();
  current = null;
  session.me = null;
  clear(root);
  root.append(h("div", { class: "welcome" }, children));
}

function unpaired() {
  welcome(
    face("quiet", true),
    h("h1", { text: t("pair.title") }),
    h("p", { text: t("pair.lead") }),
    h("p", { text: t("pair.how") }),
  );
}

async function pairWithCode(code) {
  welcome(face("companion", true), h("p", { text: t("pair.pairing") }));
  history.replaceState(null, "", "/");
  try {
    const me = await pair(code);
    enter(me);
    welcome(
      face("companion", true),
      h("h1", { text: t("pair.welcome", { name: me.viewer.name }) }),
      h("p", { text: t("pair.welcomeLead") }),
      h("button", { class: "button", text: t("pair.go"), onclick: () => start() }),
    );
  } catch (error) {
    if (!(error instanceof ApiError)) console.error(error);
    let paired = false;
    try {
      await call("me");
      paired = true;
    } catch {
      // This device was not paired before either.
    }
    welcome(
      face("quiet", true),
      h("h1", { text: t("pair.title") }),
      h("p", { text: t("pair.failed") }),
      paired ? h("button", { class: "button", text: t("pair.go"), onclick: () => start() }) : h("p", { text: t("pair.how") }),
    );
  }
}

function enter(me) {
  session.me = me;
  setLanguage(me.language);
  session.vars = { pet: me.pet_name, product: session.brand.product };
  document.title = me.pet_name;
}

async function start() {
  try {
    enter(await call("me"));
  } catch (error) {
    if (error instanceof ApiError && error.code === "not_paired") return unpaired();
    welcome(face("quiet", true), h("p", { text: t("error.network") }), h("button", { class: "button", text: "↻", onclick: () => start() }));
    return undefined;
  }
  shell();
  return undefined;
}

async function boot() {
  setLanguage((navigator.language || "en").toLowerCase().startsWith("es") ? "es" : "en");
  try {
    session.brand = await brand();
  } catch {
    // The page still explains itself without the product's look.
  }
  session.vars = { pet: "", product: session.brand.product };
  applyBrand();
  events.addEventListener("unpaired", unpaired);
  window.addEventListener("hashchange", show);
  const code = location.pathname === "/pair" ? location.hash.replace(/^#/, "") : "";
  if (code) return pairWithCode(code);
  return start();
}

boot();
