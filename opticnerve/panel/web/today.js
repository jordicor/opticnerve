// Today: the day at home as a timeline, the night summary in the morning, and earlier days.

import { call, clear, clock, fetchBlob, h, icon, longDay, placeToday, session, shiftDay, showError, t, weekday } from "./ui.js";

const KIND_ICONS = {
  noise: "noise",
  light: "light",
  dawn: "dawn",
  dark: "dark",
  someone: "someone",
  stranger: "stranger",
  conversation: "chat",
  mode: "mode",
  game: "game",
  clip: "clip",
};
const REFRESH_SECONDS = 30;

let playing = null;

function play(clipId, button) {
  playing?.pause();
  fetchBlob(`/api/clip?id=${encodeURIComponent(clipId)}`)
    .then((blob) => {
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      playing = audio;
      button.disabled = true;
      audio.addEventListener("ended", () => {
        URL.revokeObjectURL(url);
        button.disabled = false;
      });
      return audio.play();
    })
    .catch((error) => {
      button.disabled = false;
      showError(error);
    });
}

// The diary keeps English lines for the pet's mind; the page says only what it can say in its own language.
function entryBody(entry) {
  if (entry.kind === "conversation") return entry.text;
  if (entry.kind === "mode" && entry.mode) {
    const by = entry.by === "routine" ? t("today.by.routine") : entry.by === "away" ? t("today.by.away") : entry.by;
    return `${t(`mode.${entry.mode}`)} · ${by}`;
  }
  if (entry.kind === "game" && entry.game) return t(`play.${entry.game}`);
  return null;
}

export function entryRow(entry) {
  const kind = KIND_ICONS[entry.kind] ? entry.kind : "mode";
  const text = h("div", { class: "entry__text" }, h("div", { class: "entry__kind", text: t(`today.kind.${kind}`) }));
  const body = entryBody(entry);
  if (body) text.append(h("div", { class: "entry__body", text: body }));
  if (entry.clip && session.me.viewer.role === "owner") {
    const button = h("button", { type: "button", class: "entry__play" }, icon("listen", "icon--s"), t("today.play"));
    button.addEventListener("click", () => play(entry.clip, button));
    text.append(button);
  }
  return h("li", { class: `entry entry--${kind}` }, h("div", { class: "entry__icon" }, icon(KIND_ICONS[kind])), text, h("div", { class: "entry__time", text: clock(entry.at) }));
}

export function render() {
  let today = placeToday(null);
  let shown = null;
  let stopped = false;
  const chips = h("div", { class: "chips", role: "group" });
  const body = h("div");
  const el = h("div", { class: "view" }, h("div", { class: "view__head" }, h("h1", { class: "view__title", text: t("today.title") })), chips, body);

  function label(day) {
    if (day === today) return t("today.today");
    if (day === shiftDay(today, -1)) return t("today.yesterday");
    const [, , date] = day.split("-").map(Number);
    return `${t("days.long")[weekday(day)]} ${date}`;
  }

  function paintChips(days) {
    clear(chips);
    const all = days.includes(today) ? days : [today, ...days];
    for (const day of all) {
      chips.append(
        h("button", {
          type: "button",
          class: "chip",
          "aria-pressed": String(day === shown),
          text: label(day),
          onclick: () => open(day),
        }),
      );
    }
  }

  async function open(day) {
    shown = day;
    for (const chip of chips.children) chip.setAttribute("aria-pressed", String(chip.textContent === label(day)));
    try {
      const result = await call("day", { day });
      if (stopped || shown !== day) return;
      clear(body);
      body.append(h("p", { class: "day-name", text: longDay(day) }));
      if (result.summary) {
        body.append(h("section", { class: "card summary" }, h("h2", { class: "card__title" }, icon("dark"), t("today.night")), h("p", { text: result.summary })));
      }
      const entries = [...result.entries].reverse();
      body.append(
        h(
          "section",
          { class: "card" },
          entries.length ? h("ul", { class: "timeline timeline--full" }, entries.map(entryRow)) : h("p", { class: "empty", text: t("today.empty") }),
        ),
      );
    } catch (error) {
      showError(error);
    }
  }

  async function load() {
    try {
      const [state, days] = await Promise.all([call("state"), call("days")]);
      if (stopped) return;
      today = placeToday(state);
      shown = shown ?? today;
      paintChips(days);
      await open(shown);
    } catch (error) {
      showError(error);
    }
  }

  load();
  const timer = setInterval(() => {
    if (shown === today && !document.hidden) open(today);
  }, REFRESH_SECONDS * 1000);

  return {
    el,
    stop() {
      stopped = true;
      clearInterval(timer);
      playing?.pause();
    },
  };
}
