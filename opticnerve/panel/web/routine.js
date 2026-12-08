// Routine: the pet's week in blocks of Companion, Guardian, Quiet and Privacy, and "I'm away a few days".

import { call, clear, clock, dayOf, h, icon, placeToday, sheet, showError, t, toast, weekday } from "./ui.js";

const MODES = ["companion", "guardian", "quiet", "privacy"];
const WEEK = [0, 1, 2, 3, 4, 5, 6];
const DAY_MINUTES = 1440;

const TEMPLATES = {
  work: {
    default: "companion",
    blocks: [
      { days: [0, 1, 2, 3, 4], start: "08:30", end: "18:00", mode: "guardian" },
      { days: WEEK, start: "23:00", end: "07:30", mode: "quiet" },
    ],
  },
  nights: { default: "companion", blocks: [{ days: WEEK, start: "22:30", end: "07:30", mode: "quiet" }] },
  weekend: {
    default: "guardian",
    blocks: [
      { days: [4], start: "18:00", end: "23:00", mode: "companion" },
      { days: [5, 6], start: "09:00", end: "23:00", mode: "companion" },
      { days: [4, 5, 6], start: "23:00", end: "09:00", mode: "quiet" },
    ],
  },
  always: { default: "companion", blocks: [] },
};

function minutes(hhmm) {
  const [hours, mins] = hhmm.split(":").map(Number);
  return hours * 60 + mins;
}

// Each block as week intervals in minutes from Monday 00:00; a block past midnight ends the next day.
function intervals(block) {
  const start = minutes(block.start);
  let end = minutes(block.end);
  if (end <= start) end += DAY_MINUTES;
  return block.days.map((day) => [day * DAY_MINUTES + start, day * DAY_MINUTES + end]);
}

function overlaps(blocks) {
  const all = blocks.flatMap((block) => intervals(block));
  const week = 7 * DAY_MINUTES;
  for (let i = 0; i < all.length; i += 1) {
    for (let j = i + 1; j < all.length; j += 1) {
      for (const shift of [-week, 0, week]) {
        if (all[i][0] < all[j][1] + shift && all[j][0] + shift < all[i][1]) return true;
      }
    }
  }
  return false;
}

function copy(routine) {
  return { default: routine.default, blocks: routine.blocks.map((block) => ({ ...block, days: [...block.days] })) };
}

function same(a, b) {
  return JSON.stringify(copy(a)) === JSON.stringify(copy(b));
}

export function render() {
  let saved = null;
  let draft = null;
  let state = null;
  const away = h("div");
  const week = h("section", { class: "card" });
  const editor = h("div");
  const lead = h("p", { class: "view__lead" });
  const bar = h("div");
  const el = h("div", { class: "view" }, h("div", { class: "view__head" }, h("h1", { class: "view__title", text: t("routine.title") })), lead, away, week, editor, bar);

  // ---------- Away ----------

  function paintAway() {
    clear(away);
    if (state.away_until) {
      const day = dayOf(state.away_until);
      away.append(
        h(
          "section",
          { class: "card away" },
          h("h2", { class: "card__title" }, icon("away"), t("routine.away.on", { day: `${t("days.long")[weekday(day)]} ${Number(day.slice(8))}`, time: clock(state.away_until) })),
          h("button", { type: "button", class: "button button--quiet", text: t("routine.away.back"), onclick: () => setAway(null) }),
        ),
      );
      return;
    }
    away.append(
      h(
        "button",
        { type: "button", class: "card list__item away", onclick: openAway },
        h("span", { class: "entry__icon" }, icon("away")),
        h("span", { class: "list__text" }, h("span", { class: "list__label", text: t("routine.away") }), h("span", { class: "list__hint", text: t("routine.away.lead") })),
        icon("chevron", "icon--s"),
      ),
    );
  }

  function openAway() {
    const today = placeToday(state);
    const date = h("input", { type: "date", class: "input", min: today, value: today, required: true });
    const time = h("input", { type: "time", class: "input input--time", value: "18:00", required: true });
    sheet((close) => [
      h("h2", { class: "sheet__title", text: t("routine.away") }),
      h("p", { class: "sheet__lead", text: t("routine.away.lead") }),
      h("label", { class: "field" }, h("span", { class: "field__label", text: t("routine.away.until") }), date),
      h("label", { class: "field" }, h("span", { class: "field__label", text: t("routine.away.at") }), time),
      h(
        "div",
        { class: "sheet__actions" },
        h("button", { type: "button", class: "button button--quiet", text: t("common.cancel"), onclick: close }),
        h("button", {
          type: "button",
          class: "button",
          text: t("routine.away.start"),
          onclick: async () => {
            if (!date.value || !time.value) return;
            if (await setAway(`${date.value}T${time.value}:00`)) close();
          },
        }),
      ),
    ]);
  }

  async function setAway(until) {
    try {
      state = await call("set_away", { until });
      paintAway();
      paintWeek();
      return true;
    } catch (error) {
      showError(error);
      return false;
    }
  }

  // ---------- The week ----------

  function paintWeek() {
    clear(week);
    const today = state ? weekday(placeToday(state)) : -1;
    const nowMinutes = state?.now ? minutes(clock(state.now)) : -1;
    const rows = WEEK.map((day) => {
      const base = h("div", { class: `week__seg seg--${draft.default}` });
      base.style.left = "0";
      base.style.width = "100%";
      const segments = [base];
      for (const block of draft.blocks) {
        for (const [from, to] of intervals(block)) {
          for (const shift of [0, -7 * DAY_MINUTES]) {
            const start = Math.max(from + shift, day * DAY_MINUTES);
            const end = Math.min(to + shift, (day + 1) * DAY_MINUTES);
            if (end > start) {
              const segment = h("div", { class: `week__seg seg--${block.mode}` });
              segment.style.left = `${((start - day * DAY_MINUTES) / DAY_MINUTES) * 100}%`;
              segment.style.width = `${((end - start) / DAY_MINUTES) * 100}%`;
              segments.push(segment);
            }
          }
        }
      }
      if (day === today && nowMinutes >= 0) {
        const now = h("div", { class: "week__now" });
        now.style.left = `${(nowMinutes / DAY_MINUTES) * 100}%`;
        segments.push(now);
      }
      return h("div", { class: "week__row" }, h("span", { class: "week__day", text: t("days.short")[day] }), h("div", { class: "week__bar" }, segments));
    });
    week.append(
      h("div", { class: "week" }, rows),
      h("div", { class: "week__hours" }, h("span"), h("div", {}, ["0", "6", "12", "18", "24"].map((hour) => h("span", { text: hour })))),
      h("div", { class: "legend" }, MODES.map((mode) => h("span", {}, h("i", { class: `seg--${mode}` }), t(`mode.${mode}`)))),
    );
    lead.textContent = t("routine.lead", { mode: t(`mode.${draft.default}`).toLowerCase() });
  }

  // ---------- Editing ----------

  function modePick(value, onchange) {
    const buttons = MODES.map((mode) =>
      h("button", {
        type: "button",
        class: `pick--${mode}`,
        text: t(`mode.${mode}`),
        "aria-pressed": String(mode === value),
        onclick: () => {
          for (const button of buttons) button.setAttribute("aria-pressed", String(button === buttons[MODES.indexOf(mode)]));
          onchange(mode);
        },
      }),
    );
    return h("div", { class: "mode-pick", role: "group" }, buttons);
  }

  function blockCard(block, index) {
    const from = h("input", { type: "time", class: "input input--time", value: block.start, "aria-label": t("routine.from") });
    const to = h("input", { type: "time", class: "input input--time", value: block.end, "aria-label": t("routine.to") });
    const overnight = h("p", { class: "muted small block__note", text: t("routine.overnight"), hidden: minutes(block.end) > minutes(block.start) });
    const card = h("div", { class: `block block--${block.mode}` });
    const changed = () => {
      overnight.hidden = minutes(block.end) > minutes(block.start);
      card.className = `block block--${block.mode}`;
      update(false);
    };
    from.addEventListener("change", () => {
      if (from.value) block.start = from.value;
      changed();
    });
    to.addEventListener("change", () => {
      if (to.value) block.end = to.value;
      changed();
    });
    const days = h(
      "div",
      { class: "daypick", role: "group", "aria-label": t("routine.days") },
      WEEK.map((day) => {
        const button = h("button", {
          type: "button",
          text: t("days.short")[day],
          "aria-label": t("days.long")[day],
          "aria-pressed": String(block.days.includes(day)),
          onclick: () => {
            const on = block.days.includes(day);
            if (on && block.days.length === 1) return;
            block.days = on ? block.days.filter((item) => item !== day) : [...block.days, day].sort();
            button.setAttribute("aria-pressed", String(!on));
            changed();
          },
        });
        return button;
      }),
    );
    card.append(
      h(
        "div",
        { class: "block__times" },
        from,
        h("span", { class: "muted", "aria-hidden": "true", text: "→" }),
        to,
        h("button", {
          type: "button",
          class: "icon-button",
          "aria-label": t("routine.remove"),
          onclick: () => {
            draft.blocks.splice(index, 1);
            update(true);
          },
        }, icon("trash", "icon--s")),
      ),
      overnight,
      days,
      modePick(block.mode, (mode) => {
        block.mode = mode;
        changed();
      }),
    );
    return card;
  }

  function paintEditor() {
    clear(editor);
    editor.append(
      h("h2", { class: "section-title", text: t("routine.templates") }),
      h(
        "div",
        { class: "chips" },
        Object.keys(TEMPLATES).map((key) =>
          h("button", {
            type: "button",
            class: "chip",
            text: t(`routine.tpl.${key}`),
            onclick: () => {
              draft = copy(TEMPLATES[key]);
              update(true);
            },
          }),
        ),
      ),
      h("h2", { class: "section-title", text: t("routine.default") }),
      h("section", { class: "card" }, modePick(draft.default, (mode) => {
        draft.default = mode;
        update(false);
      })),
      h("h2", { class: "section-title", text: t("routine.title") }),
      ...draft.blocks.map(blockCard),
      h("button", {
        type: "button",
        class: "add-card",
        onclick: () => {
          draft.blocks.push({ days: [0, 1, 2, 3, 4], start: "09:00", end: "17:00", mode: "guardian" });
          update(true);
        },
      }, icon("plus"), t("routine.addBlock")),
    );
  }

  function paintBar() {
    clear(bar);
    if (same(draft, saved)) return;
    const clash = overlaps(draft.blocks);
    bar.append(
      h(
        "div",
        { class: "savebar", role: "status" },
        h("span", { text: clash ? t("error.routine.invalid") : t("routine.unsaved") }),
        h("button", {
          type: "button",
          class: "button button--quiet",
          text: t("routine.discard"),
          onclick: () => {
            draft = copy(saved);
            update(true);
          },
        }),
        h("button", { type: "button", class: "button", text: t("common.save"), disabled: clash, onclick: save }),
      ),
    );
  }

  function update(rebuild) {
    paintWeek();
    if (rebuild) paintEditor();
    else lead.textContent = t("routine.lead", { mode: t(`mode.${draft.default}`).toLowerCase() });
    paintBar();
  }

  async function save() {
    try {
      const result = await call("set_routine", { routine: copy(draft) });
      saved = copy(result);
      draft = copy(result);
      update(true);
      toast(t("routine.saved"));
    } catch (error) {
      if (error.code === "invalid") toast(t("error.routine.invalid"), true);
      else showError(error);
    }
  }

  Promise.all([call("routine"), call("state")])
    .then(([routine, current]) => {
      state = current;
      saved = copy(routine);
      draft = copy(routine);
      paintAway();
      update(true);
    })
    .catch(showError);

  return { el, stop() {} };
}
