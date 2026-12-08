// Settings (owner): the pet, cameras and rooms, brain and keys, privacy and PIN, alerts, devices, and advanced.

import { ago, ApiError, askPin, call, clear, clock, confirmSheet, errorText, fetchBlob, h, icon, keypadSheet, segmented, session, sheet, showError, switchRow, t, toast } from "./ui.js";

const PRIVACY = ["panorama", "keep_sounds", "share_images"];
const ALERT_KINDS = [
  ["stranger", "stranger"],
  ["noise", "noise"],
  ["light", "light"],
];
const CAMERA_MODELS = ["C210", "C200"];
// Product names stay as their makers write them.
const BRAIN_NAMES = { chatgpt: "ChatGPT", ollama: "Ollama", openai: "OpenAI" };
const VOICE_NAMES = { gemini: "Gemini Live", openai: "OpenAI Realtime", "openai-live": "GPT-Live", xai: "Grok (xAI)", elevenlabs: "ElevenLabs Agents" };
const MIC_GAIN = [-20, 30];
const TELEGRAM_TOKEN = "TELEGRAM_BOT_TOKEN";
const LINK_POLL_MS = 2500;
const LINK_MINUTES = 10;

// A small spinning ring while the engine works.
function wait(text) {
  return h("div", { class: "wait", role: "status" }, h("span", { class: "wait__ring", "aria-hidden": "true" }), h("span", { text }));
}

function pinUnlocked() {
  const until = session.me.pin.unlocked_until;
  return Boolean(until) && new Date(until) > new Date();
}

// A known key in the page's language, else what the engine said.
function label(key, fallback) {
  const text = t(key);
  return text === key ? fallback : text;
}

function sizeText(megabytes) {
  return megabytes < 1 ? `${Math.round(megabytes * 1000)} KB` : `${Math.round(megabytes)} MB`;
}

// The page's own policy allows no inline style attribute: the width goes through the element's style.
function progressBar(percent) {
  const bar = h("div", { class: "progress__bar" });
  bar.style.width = `${percent}%`;
  return bar;
}

function checkRow(check) {
  return h(
    "div",
    { class: `check check--${check.status}` },
    h("span", { class: "check__dot" }),
    h(
      "div",
      { class: "list__text" },
      h("div", { class: "check__title", text: label(`check.${check.id}`, check.id) }),
      h("div", { class: "check__message", text: check.message }),
      check.status !== "ok" && check.fix ? h("div", { class: "check__fix", text: check.fix }) : null,
    ),
  );
}

function row(label, control, hint) {
  return h("div", { class: "list__item" }, h("div", { class: "list__text" }, h("div", { class: "list__label", text: label }), hint ? h("div", { class: "list__hint", text: hint }) : null), control);
}

function personaName(id) {
  const key = `persona.${id}`;
  const text = t(key);
  return text === key ? id : text;
}

export function render() {
  let saved = null;
  let draft = null;
  let refreshDevices = () => {};
  const stops = [];
  const body = h("div");
  const bar = h("div");
  const el = h("div", { class: "view" }, h("div", { class: "view__head" }, h("h1", { class: "view__title", text: t("settings.title") })), body, bar);

  function changes() {
    const out = {};
    for (const key of ["pet_name", "persona", "language", "volume", "babble", "quiet_hours"]) {
      if (JSON.stringify(draft[key]) !== JSON.stringify(saved[key])) out[key] = draft[key];
    }
    if (JSON.stringify(draft.cameras) !== JSON.stringify(saved.cameras)) out.cameras = draft.cameras.map(({ name, room }) => ({ name, room }));
    if (JSON.stringify(draft.brains) !== JSON.stringify(saved.brains)) out.brains = draft.brains;
    return out;
  }

  function paintBar() {
    clear(bar);
    if (!Object.keys(changes()).length) return;
    bar.append(
      h(
        "div",
        { class: "savebar", role: "status" },
        h("span", { text: t("routine.unsaved") }),
        h("button", {
          type: "button",
          class: "button button--quiet",
          text: t("routine.discard"),
          onclick: () => {
            draft = structuredClone(saved);
            paint();
          },
        }),
        h("button", { type: "button", class: "button", text: t("settings.save"), onclick: save }),
      ),
    );
  }

  async function save() {
    try {
      const result = await call("update_settings", { changes: changes() });
      const restart = result.restart;
      delete result.restart;
      saved = result;
      draft = structuredClone(result);
      if (saved.pet_name !== session.vars.pet) {
        session.vars.pet = saved.pet_name;
        session.me.pet_name = saved.pet_name;
      }
      paint();
      toast(restart ? t("settings.restart") : t("settings.saved"));
    } catch (error) {
      showError(error);
    }
  }

  // ---------- Sections ----------

  function petSection() {
    const name = h("input", { type: "text", class: "input", value: draft.pet_name, maxlength: 24, "aria-label": t("settings.name") });
    name.addEventListener("input", () => {
      draft.pet_name = name.value.trim();
      paintBar();
    });
    const persona = h(
      "select",
      { class: "select", "aria-label": t("settings.persona") },
      draft.personas.map((id) => h("option", { value: id, text: personaName(id), selected: id === draft.persona })),
    );
    persona.addEventListener("change", () => {
      draft.persona = persona.value;
      paintBar();
    });
    const volume = h("input", { type: "range", class: "range", min: 5, max: 100, step: 5, value: draft.volume, "aria-label": t("settings.volume") });
    const fill = () => volume.style.setProperty("--fill", `${((volume.value - volume.min) / (volume.max - volume.min)) * 100}%`);
    fill();
    volume.addEventListener("input", () => {
      draft.volume = Number(volume.value);
      fill();
      paintBar();
    });
    const [from, to] = (draft.quiet_hours || "23:00-07:30").split("-");
    const start = h("input", { type: "time", class: "input input--time", value: from, "aria-label": t("routine.from") });
    const end = h("input", { type: "time", class: "input input--time", value: to, "aria-label": t("routine.to") });
    const times = h("div", { class: "row", hidden: !draft.quiet_hours }, start, h("span", { class: "muted", text: t("routine.to") }), end);
    const setQuiet = (on) => {
      draft.quiet_hours = on ? `${start.value}-${end.value}` : null;
      times.hidden = !on;
      paintBar();
    };
    start.addEventListener("change", () => setQuiet(true));
    end.addEventListener("change", () => setQuiet(true));
    return [
      h("h2", { class: "section-title", text: draft.pet_name || session.vars.pet }),
      h(
        "section",
        { class: "card" },
        h("label", { class: "field" }, h("span", { class: "field__label", text: t("settings.name") }), name),
        h("label", { class: "field" }, h("span", { class: "field__label", text: t("settings.persona") }), persona),
        h(
          "div",
          { class: "field" },
          h("span", { class: "field__label", text: t("settings.language") }),
          segmented(
            [
              ["es", t("language.es")],
              ["en", t("language.en")],
            ],
            draft.language,
            (value) => {
              draft.language = value;
              paintBar();
            },
          ),
        ),
        h("label", { class: "field" }, h("span", { class: "field__label", text: t("settings.volume") }), volume),
        h(
          "div",
          { class: "list" },
          switchRow({
            label: t("settings.babble"),
            hint: t("settings.babble.hint"),
            checked: draft.babble,
            onchange: (value) => {
              draft.babble = value;
              paintBar();
            },
          }),
          switchRow({ label: t("settings.quiet"), hint: t("settings.quiet.hint"), checked: Boolean(draft.quiet_hours), onchange: setQuiet }),
          times,
        ),
      ),
    ];
  }

  function camerasSection() {
    return [
      h("h2", { class: "section-title", text: t("settings.cameras") }),
      h(
        "section",
        { class: "card" },
        h(
          "div",
          { class: "list" },
          draft.cameras.map((camera) => {
            const room = h("input", { type: "text", class: "input", value: camera.room || "", maxlength: 32, placeholder: t("settings.room"), "aria-label": t("settings.room") });
            room.addEventListener("input", () => {
              camera.room = room.value.trim();
              paintBar();
            });
            return h("div", { class: "list__item" }, h("span", { class: "entry__icon" }, icon("camera")), h("div", { class: "list__text" }, h("div", { class: "list__label", text: [camera.profile, camera.model].filter(Boolean).join(" · ") }), room));
          }),
        ),
      ),
      h("button", { type: "button", class: "add-card", onclick: addCamera }, icon("plus"), t("settings.camera.add")),
    ];
  }

  // Find the camera on the network (or type its address), give its camera account, check it answers, save it.
  function addCamera() {
    let closed = false;
    let found = [];
    sheet(
      (close) => {
        const body = h("div");
        const show = (...parts) => {
          clear(body);
          body.append(h("h2", { class: "sheet__title", text: t("settings.camera.add") }), ...parts.filter(Boolean));
        };

        function search() {
          show(h("p", { class: "sheet__lead", text: t("settings.camera.searchLead") }), wait(t("settings.camera.searching")));
          call("discover_cameras")
            .then((cameras) => {
              found = cameras;
              if (!closed) pick();
            })
            .catch((error) => {
              if (closed) return;
              showError(error);
              pick();
            });
        }

        function pick() {
          const fresh = found.filter((camera) => !camera.added);
          show(
            h("p", { class: "sheet__lead", text: fresh.length ? t("settings.camera.pick") : t("settings.camera.noneFound") }),
            found.length
              ? h(
                  "div",
                  { class: "picks" },
                  found.map((camera) =>
                    h(
                      "button",
                      { type: "button", class: "pick", disabled: camera.added, onclick: () => details({ host: camera.host, model: camera.model }) },
                      h("span", { class: "entry__icon" }, icon("camera")),
                      h("span", { class: "list__text" }, h("span", { class: "list__label", text: camera.name || camera.host }), h("span", { class: "list__hint", text: camera.host })),
                      camera.added ? h("span", { class: "tag", text: t("settings.camera.added") }) : icon("chevron", "icon--s"),
                    ),
                  ),
                )
              : null,
            h(
              "div",
              { class: "sheet__actions" },
              h("button", { type: "button", class: "button button--quiet", text: t("settings.camera.searchAgain"), onclick: search }),
              h("button", { type: "button", class: "button button--quiet", text: t("settings.camera.typeAddress"), onclick: () => details({ host: "", model: null }) }),
            ),
          );
        }

        function details(values, problem) {
          const host = h("input", { type: "text", class: "input", value: values.host || "", inputmode: "decimal", autocomplete: "off", spellcheck: "false", placeholder: "192.168.1.50" });
          const user = h("input", { type: "text", class: "input", value: values.user || "", autocomplete: "off", spellcheck: "false", autocapitalize: "off" });
          const password = h("input", { type: "password", class: "input", value: values.password || "", autocomplete: "new-password" });
          const room = h("input", { type: "text", class: "input", value: values.room || "", maxlength: 32, placeholder: t("settings.camera.roomPlaceholder") });
          let model = values.model || CAMERA_MODELS[0];
          const add = h("button", { type: "button", class: "button", text: t("settings.camera.addButton") });
          const ready = () => {
            add.disabled = !(host.value.trim() && user.value.trim() && password.value && room.value.trim());
          };
          for (const input of [host, user, password, room]) input.addEventListener("input", ready);
          ready();
          add.addEventListener("click", () => check({ host: host.value.trim(), user: user.value.trim(), password: password.value, model, room: room.value.trim() }));
          show(
            h("p", { class: "sheet__lead", text: t("settings.camera.accountLead") }),
            problem ? h("p", { class: "notice notice--danger", role: "alert" }, problem.text, problem.detail ? h("span", { class: "notice__detail", text: problem.detail }) : null) : null,
            h("label", { class: "field" }, h("span", { class: "field__label", text: t("settings.camera.host") }), host),
            h("label", { class: "field" }, h("span", { class: "field__label", text: t("settings.camera.user") }), user),
            h("label", { class: "field" }, h("span", { class: "field__label", text: t("settings.camera.password") }), password),
            h(
              "div",
              { class: "field" },
              h("span", { class: "field__label", text: t("settings.camera.model") }),
              segmented(
                CAMERA_MODELS.map((name) => [name, name]),
                model,
                (value) => (model = value),
              ),
            ),
            h("label", { class: "field" }, h("span", { class: "field__label", text: t("settings.room") }), room),
            h("div", { class: "sheet__actions" }, h("button", { type: "button", class: "button button--quiet", text: t("common.back"), onclick: found.length ? pick : search }), add),
          );
          (values.host ? user : host).focus({ preventScroll: true });
        }

        async function check(values) {
          show(h("p", { class: "sheet__lead", text: t("settings.camera.checkingLead") }), wait(t("settings.camera.checking")));
          try {
            const camera = await call("add_camera", values);
            if (closed) return;
            show(
              h("div", { class: "done" }, h("span", { class: "done__mark" }, icon("check")), h("p", { class: "sheet__lead", text: t("settings.camera.done", { room: camera.room }) })),
              h("div", { class: "sheet__actions" }, h("button", { type: "button", class: "button", text: t("common.done"), onclick: close })),
            );
          } catch (error) {
            if (closed) return;
            if (error instanceof ApiError && error.code === "cancelled") {
              details(values);
              return;
            }
            const refused = error instanceof ApiError && error.code === "invalid";
            details(values, { text: refused ? t("settings.camera.refused") : errorText(error), detail: refused ? error.data.message : null });
          }
        }

        search();
        return body;
      },
      {
        onClose: () => {
          closed = true;
          refreshSettings();
        },
      },
    );
  }

  function brainsSection() {
    const choose = (options, value, names, onchange, none) => {
      const select = h(
        "select",
        { class: "select" },
        none ? h("option", { value: "", text: none, selected: !value }) : null,
        options.map((id) => h("option", { value: id, text: names[id] || id, selected: id === value })),
      );
      select.addEventListener("change", () => {
        onchange(select.value || null);
        paintBar();
      });
      return select;
    };
    const mind = choose(draft.choices.mind, draft.brains.mind, BRAIN_NAMES, (value) => (draft.brains.mind = value), t("settings.brain.mindOff"));
    const voice = choose(draft.choices.voice, draft.brains.voice, VOICE_NAMES, (value) => (draft.brains.voice = value));
    const voiceName = h("input", { type: "text", class: "input", value: draft.brains.voice_name || "", maxlength: 60, autocomplete: "off", spellcheck: "false", placeholder: t("settings.brain.voiceNameDefault") });
    voiceName.addEventListener("input", () => {
      draft.brains.voice_name = voiceName.value.trim() || null;
      paintBar();
    });
    const secrets = draft.secrets.filter((secret) => secret.name !== TELEGRAM_TOKEN).map((secret) => {
      const button = h("button", { type: "button", class: "chip", text: secret.set ? t("settings.secret.change") : t("settings.secret.add") });
      button.addEventListener("click", () => setSecret(secret));
      return row(secretLabel(secret), button, secret.set ? t("settings.secret.set") : t("settings.secret.unset"));
    });
    return [
      h("h2", { class: "section-title", text: t("settings.brains") }),
      h(
        "section",
        { class: "card" },
        h("label", { class: "field" }, h("span", { class: "field__label", text: t("settings.brain.mind") }), mind, h("span", { class: "field__hint", text: t("settings.brain.mindHint") })),
        h("label", { class: "field" }, h("span", { class: "field__label", text: t("settings.brain.voice") }), voice, h("span", { class: "field__hint", text: t("settings.brain.voiceHint") })),
        h("label", { class: "field" }, h("span", { class: "field__label", text: t("settings.brain.voiceName") }), voiceName, h("span", { class: "field__hint", text: t("settings.brain.voiceNameHint") })),
        h("div", { class: "list" }, secrets),
      ),
    ];
  }

  // The engine names each key in English; the page says it in its own language when it knows how.
  function secretLabel(secret) {
    const key = `settings.secret.name.${secret.name}`;
    const text = t(key);
    return text === key ? secret.label : text;
  }

  function setSecret(secret, lead = t("settings.secret.lead")) {
    const input = h("input", { type: "password", class: "input", autocomplete: "off", spellcheck: "false", placeholder: t("settings.secret.placeholder") });
    sheet((close) => [
      h("h2", { class: "sheet__title", text: secretLabel(secret) }),
      h("p", { class: "sheet__lead", text: lead }),
      input,
      h(
        "div",
        { class: "sheet__actions" },
        h("button", { type: "button", class: "button button--quiet", text: t("common.cancel"), onclick: close }),
        h("button", {
          type: "button",
          class: "button",
          text: t("common.save"),
          onclick: async () => {
            const value = input.value.trim();
            if (!value) return;
            try {
              await call("set_secret", { name: secret.name, value });
              input.value = "";
              close();
              toast(t("settings.secret.saved"));
              refreshSettings();
            } catch (error) {
              showError(error);
            }
          },
        }),
      ),
    ]);
  }

  function privacySection() {
    const switches = PRIVACY.map((key) =>
      switchRow({
        label: t(`settings.privacy.${key}`),
        hint: t(`settings.privacy.${key}.hint`),
        checked: saved.privacy[key],
        onchange: async (value, input) => {
          input.disabled = true;
          try {
            // Only this switch: a screen opened earlier must not send back another switch's old value.
            const result = await call("update_settings", { changes: { privacy: { [key]: value } } });
            saved.privacy = result.privacy;
            draft.privacy = structuredClone(result.privacy);
            if (result.restart) toast(t("settings.restart"));
          } catch (error) {
            input.checked = !value;
            showError(error);
          } finally {
            input.disabled = false;
          }
        },
      }),
    );
    const pin = session.me.pin.set;
    return [
      h("h2", { class: "section-title", text: t("settings.privacy") }),
      h(
        "section",
        { class: "card" },
        h(
          "div",
          { class: "list" },
          switches,
          h(
            "div",
            { class: "list__item" },
            h("span", { class: "entry__icon" }, icon("lock")),
            h("div", { class: "list__text" }, h("div", { class: "list__label", text: t("settings.pin") }), h("div", { class: "list__hint", text: pin ? t("settings.pin.on") : t("settings.pin.off") })),
            h("button", { type: "button", class: "chip", text: pin ? t("settings.pin.change") : t("settings.pin.set"), onclick: setPin }),
          ),
        ),
      ),
    ];
  }

  // A new PIN, typed twice. With one set, the current one comes first.
  async function setPin() {
    if (session.me.pin.set && !pinUnlocked()) {
      try {
        await askPin();
      } catch (error) {
        showError(error);
        return;
      }
    }
    let first = "";
    const again = (pad, text) => {
      first = "";
      pad.ask(t("settings.pin.new"), t("settings.pin.newLead"));
      pad.fail(text);
    };
    keypadSheet({
      title: t("settings.pin.new"),
      lead: t("settings.pin.newLead"),
      submit: async (digits, pad) => {
        if (!first) {
          first = digits;
          pad.ask(t("settings.pin.again"), t("settings.pin.againLead"));
          return false;
        }
        if (digits !== first) {
          again(pad, t("settings.pin.mismatch"));
          return false;
        }
        try {
          session.me = await call("set_pin", { pin: digits });
          toast(t("settings.pin.saved"));
          paint();
          return true;
        } catch (error) {
          if (error instanceof ApiError && error.code === "cancelled") return true;
          again(pad, errorText(error));
          return false;
        }
      },
    });
  }

  // ---------- Alerts while away (Telegram) ----------

  function alertsSection() {
    const alerts = saved.alerts;
    const token = saved.secrets.find((secret) => secret.name === TELEGRAM_TOKEN);
    const card = h("section", { class: "card" }, h("p", { class: "muted alerts__lead", text: t("settings.alerts.lead") }));
    if (!token.set) {
      card.append(
        h("ol", { class: "how" }, h("li", { text: t("settings.alerts.step1") }), h("li", { text: t("settings.alerts.step2") })),
        h("button", { type: "button", class: "button button--wide", text: t("settings.alerts.token"), onclick: () => setSecret(token, t("settings.alerts.tokenLead")) }),
      );
    } else if (!alerts.chat) {
      card.append(
        h("button", { type: "button", class: "button button--wide", onclick: linkAlerts }, icon("plane"), t("settings.alerts.link")),
        h("div", { class: "center" }, h("button", { type: "button", class: "link small", text: t("settings.alerts.tokenChange"), onclick: () => setSecret(token, t("settings.alerts.tokenLead")) })),
      );
    } else {
      const test = h("button", { type: "button", class: "chip", text: t("settings.alerts.test") });
      test.addEventListener("click", async () => {
        test.disabled = true;
        try {
          await call("test_alert");
          toast(t("settings.alerts.tested", { chat: alerts.chat }));
        } catch (error) {
          showError(error);
        } finally {
          test.disabled = false;
          refreshSettings();
        }
      });
      card.append(
        h(
          "div",
          { class: "list" },
          h(
            "div",
            { class: "list__item" },
            h("span", { class: "entry__icon" }, icon("plane")),
            h("div", { class: "list__text" }, h("div", { class: "list__label", text: t("settings.alerts.to", { chat: alerts.chat }) }), h("button", { type: "button", class: "link small", text: t("settings.alerts.relink"), onclick: linkAlerts })),
            test,
          ),
          alerts.last_error ? h("p", { class: "notice notice--danger", role: "alert", text: t("settings.alerts.failed", { error: alerts.last_error }) }) : null,
          ALERT_KINDS.map(([kind, glyph]) =>
            h("label", { class: "list__item" }, h("span", { class: "entry__icon" }, icon(glyph)), h("div", { class: "list__text" }, h("div", { class: "list__label", text: t(`settings.alerts.kind.${kind}`) })), alertSwitch(kind)),
          ),
        ),
      );
    }
    return [h("h2", { class: "section-title", text: t("settings.alerts") }), card];
  }

  function alertSwitch(kind) {
    const input = h("input", { type: "checkbox", class: "switch", role: "switch", checked: saved.alerts.kinds[kind] });
    input.addEventListener("change", async () => {
      input.disabled = true;
      try {
        // Only the kinds: other settings on this screen may have unsaved changes.
        const result = await call("update_settings", { changes: { alerts: { kinds: { ...saved.alerts.kinds, [kind]: input.checked } } } });
        saved.alerts = result.alerts;
        draft.alerts = structuredClone(result.alerts);
      } catch (error) {
        input.checked = !input.checked;
        showError(error);
      } finally {
        input.disabled = false;
      }
    });
    return input;
  }

  // The owner sends the bot a one-time code from the phone that should get the alerts.
  async function linkAlerts() {
    let link;
    try {
      link = await call("link_alerts");
    } catch (error) {
      if (error instanceof ApiError && error.code === "unavailable") toast(t("settings.alerts.linkFailed"), true);
      else showError(error);
      return;
    }
    let timer = 0;
    let closed = false;
    const deadline = Date.now() + LINK_MINUTES * 60 * 1000;
    sheet(
      (close) => {
        const status = h("div", { class: "link-status" }, wait(t("settings.alerts.waiting")));
        const poll = async () => {
          if (closed) return;
          if (Date.now() > deadline) {
            clear(status);
            status.append(
              h("p", { class: "notice", text: t("settings.alerts.expired") }),
              h("button", {
                type: "button",
                class: "button button--quiet button--wide",
                text: t("settings.alerts.newCode"),
                onclick: () => {
                  close();
                  linkAlerts();
                },
              }),
            );
            return;
          }
          try {
            const alerts = await call("finish_alerts_link");
            if (closed) return;
            clear(status);
            status.append(
              h("div", { class: "done" }, h("span", { class: "done__mark" }, icon("check")), h("p", { class: "sheet__lead", text: t("settings.alerts.linked", { chat: alerts.chat }) })),
              h("div", { class: "sheet__actions" }, h("button", { type: "button", class: "button", text: t("common.done"), onclick: close })),
            );
          } catch (error) {
            if (closed) return;
            if (error instanceof ApiError && error.code === "not_found") {
              timer = setTimeout(poll, LINK_POLL_MS);
              return;
            }
            clear(status);
            status.append(h("p", { class: "notice notice--danger", role: "alert", text: errorText(error) }));
          }
        };
        timer = setTimeout(poll, LINK_POLL_MS);
        return [
          h("h2", { class: "sheet__title", text: t("settings.alerts.link") }),
          h("p", { class: "sheet__lead", text: t("settings.alerts.linkLead") }),
          h("a", { class: "button button--wide", href: `https://t.me/${encodeURIComponent(link.bot)}?start=${encodeURIComponent(link.code)}`, target: "_blank", rel: "noopener noreferrer" }, icon("plane"), t("settings.alerts.open", { bot: link.bot })),
          h("p", { class: "muted small or", text: t("settings.alerts.orSend", { bot: link.bot }) }),
          h("code", { class: "url", text: `/start ${link.code}` }),
          status,
        ];
      },
      {
        onClose: () => {
          closed = true;
          clearTimeout(timer);
          refreshSettings();
        },
      },
    );
  }

  function devicesSection() {
    const list = h("div", { class: "list" }, h("p", { class: "muted", text: "…" }));
    const card = h("section", { class: "card" }, list, h("button", { type: "button", class: "add-card", onclick: pairDevice }, icon("plus"), t("settings.devices.add")));
    refreshDevices = () =>
      call("devices")
      .then((devices) => {
        clear(list);
        for (const device of devices) {
          const revoke = device.this ? h("span", { class: "tag tag--owner", text: t("settings.devices.this") }) : h("button", { type: "button", class: "chip", text: t("settings.devices.revoke") });
          if (!device.this) {
            revoke.addEventListener("click", async () => {
              const sure = await confirmSheet({ title: t("settings.devices.revoke"), lead: `${device.label} · ${device.person}`, confirm: t("settings.devices.revoke"), danger: true });
              if (!sure) return;
              try {
                await call("revoke_device", { device_id: device.id });
                toast(t("settings.devices.revoked"));
                refreshDevices();
              } catch (error) {
                showError(error);
              }
            });
          }
          list.append(
            h(
              "div",
              { class: "list__item" },
              h("span", { class: "entry__icon" }, icon("device")),
              h("div", { class: "list__text" }, h("div", { class: "list__label", text: device.label }), h("div", { class: "list__hint", text: `${device.person} · ${t("settings.devices.lastSeen", { when: ago(device.last_seen) })}` })),
              revoke,
            ),
          );
        }
      })
      .catch(showError);
    refreshDevices();
    return [h("h2", { class: "section-title", text: t("settings.devices") }), card];
  }

  async function pairDevice() {
    let people;
    try {
      people = await call("people");
    } catch (error) {
      showError(error);
      return;
    }
    let qrUrl = "";
    sheet(
      (close) => {
        const body = h("div");
        const whose = h("select", { class: "select" }, people.map((person) => h("option", { value: person.id, text: person.name })));
        const label = h("input", { type: "text", class: "input", maxlength: 40, placeholder: t("settings.devices.labelPlaceholder") });
        const create = h("button", { type: "button", class: "button", text: t("settings.devices.create") });
        create.addEventListener("click", async () => {
          create.disabled = true;
          try {
            const pairing = await call("add_device", { person_id: whose.value, label: label.value.trim() || whose.selectedOptions[0].text });
            const blob = await fetchBlob(pairing.qr);
            qrUrl = URL.createObjectURL(blob);
            clear(body);
            body.append(
              h("h2", { class: "sheet__title", text: t("settings.devices.add") }),
              h("img", { class: "qr", src: qrUrl, alt: "" }),
              h("p", { class: "sheet__lead", text: t("settings.devices.scan") }),
              h("code", { class: "url", text: pairing.url }),
              h("p", { class: "muted small", text: t("settings.devices.expires", { time: clock(pairing.expires_at) }) }),
              h("div", { class: "sheet__actions" }, h("button", { type: "button", class: "button", text: t("common.close"), onclick: close })),
            );
          } catch (error) {
            create.disabled = false;
            showError(error);
          }
        });
        body.append(
          h("h2", { class: "sheet__title", text: t("settings.devices.add") }),
          h("label", { class: "field" }, h("span", { class: "field__label", text: t("settings.devices.whose") }), whose),
          h("label", { class: "field" }, h("span", { class: "field__label", text: t("settings.devices.label") }), label),
          h("div", { class: "sheet__actions" }, h("button", { type: "button", class: "button button--quiet", text: t("common.cancel"), onclick: close }), create),
        );
        return body;
      },
      {
        onClose: () => {
          if (qrUrl) URL.revokeObjectURL(qrUrl);
          refreshDevices();
        },
      },
    );
  }

  function advancedSection() {
    const inside = h("div", { class: "advanced" });
    let timer = 0;
    stops.push(() => clearTimeout(timer));
    const disclosure = h(
      "details",
      { class: "card disclosure" },
      h("summary", { class: "disclosure__summary" }, h("span", { class: "grow", text: t("settings.advanced.summary") }), icon("chevron", "icon--s disclosure__chevron")),
      inside,
    );
    disclosure.addEventListener("toggle", () => {
      clearTimeout(timer);
      if (disclosure.open) fetchAdvanced();
    });

    async function fetchAdvanced() {
      try {
        paintAdvanced(await call("advanced"));
      } catch (error) {
        showError(error);
      }
    }

    async function change(changes) {
      try {
        const result = await call("update_advanced", { changes });
        if (result.restart) toast(t("settings.restart"));
        delete result.restart;
        paintAdvanced(result);
      } catch (error) {
        showError(error);
        fetchAdvanced();
      }
    }

    function paintAdvanced(advanced) {
      clearTimeout(timer);
      clear(inside);
      inside.append(micPart(advanced.audio), hearingPart(advanced.hearing), modelsPart(advanced.models), relayPart(advanced.relay), checkPart());
      // A download goes on by itself: follow it while this part is open.
      if (disclosure.open && advanced.models.some((model) => model.state === "downloading")) timer = setTimeout(fetchAdvanced, 1000);
    }

    function part(glyph, title, ...children) {
      return h("div", { class: "advanced__part" }, h("h3", { class: "advanced__title" }, icon(glyph, "icon--s"), title), ...children);
    }

    function micPart(audio) {
      const gain = h("input", { type: "range", class: "range", min: MIC_GAIN[0], max: MIC_GAIN[1], step: 1, value: audio.mic_gain_db, "aria-label": t("settings.mic.gain") });
      const shown = h("output", { class: "range__value" });
      const fill = () => {
        gain.style.setProperty("--fill", `${((gain.value - gain.min) / (gain.max - gain.min)) * 100}%`);
        const value = Number(gain.value);
        shown.textContent = `${value > 0 ? "+" : ""}${value} dB`;
      };
      fill();
      gain.addEventListener("input", fill);
      gain.addEventListener("change", () => change({ audio: { mic_gain_db: Number(gain.value) } }));
      return part(
        "mic",
        t("settings.mic"),
        h("div", { class: "field" }, h("span", { class: "field__label field__label--row" }, h("span", { class: "grow", text: t("settings.mic.gain") }), shown), gain),
        h(
          "div",
          { class: "field" },
          h("span", { class: "field__label", text: t("settings.mic.processing") }),
          segmented(
            audio.processing_modes.map((mode) => [mode, label(`settings.mic.mode.${mode}`, mode)]),
            audio.processing,
            (value) => change({ audio: { processing: value } }),
          ),
        ),
      );
    }

    function hearingPart(hearing) {
      return part(
        "ear",
        t("settings.hearing"),
        h("p", { class: "muted small", text: t("settings.hearing.lead") }),
        h(
          "div",
          { class: "choices", role: "radiogroup" },
          hearing.backends.map((backend) => {
            const chosen = backend.id === hearing.backend;
            return h(
              "button",
              { type: "button", class: "choice", role: "radio", "aria-checked": String(chosen), onclick: () => !chosen && change({ hearing: { backend: backend.id } }) },
              h("span", { class: "choice__dot", "aria-hidden": "true" }),
              h(
                "span",
                { class: "list__text" },
                h("span", { class: "list__label", text: label(`settings.hearing.${backend.id}`, backend.id) }),
                h("span", { class: `list__hint${backend.ready ? "" : " list__hint--warn"}`, text: backend.ready ? t("settings.hearing.ready") : label(`settings.hearing.${backend.id}.missing`, backend.problem) }),
              ),
            );
          }),
        ),
      );
    }

    function modelsPart(models) {
      return part(
        "someone",
        t("settings.models"),
        models.map((model) => {
          const percent = Math.round((model.progress ?? 0) * 100);
          let side;
          if (model.state === "installed") side = h("span", { class: "tag tag--ok" }, icon("check", "icon--s"), t("settings.models.installed"));
          else if (model.state === "downloading") side = h("span", { class: "tag", text: `${percent}%` });
          else side = h("button", { type: "button", class: "chip", text: model.state === "failed" ? t("settings.models.retry") : t("settings.models.fetch"), onclick: () => fetchModel(model) });
          return h(
            "div",
            { class: "model" },
            h(
              "div",
              { class: "model__head" },
              h("div", { class: "list__text" }, h("div", { class: "list__label", text: label(`settings.models.${model.name}`, model.purpose) }), h("div", { class: "list__hint", text: `${model.name} · ${sizeText(model.size_mb)}` })),
              side,
            ),
            model.state === "downloading" ? h("div", { class: "progress", role: "progressbar", "aria-valuenow": percent, "aria-valuemin": 0, "aria-valuemax": 100 }, progressBar(percent)) : null,
            model.state === "failed" && model.error ? h("p", { class: "notice notice--danger", text: model.error }) : null,
            h("p", { class: "model__license", text: t("settings.models.license", { license: model.license }) }),
          );
        }),
      );
    }

    async function fetchModel(model) {
      try {
        paintAdvanced(await call("fetch_model", { name: model.name }));
      } catch (error) {
        showError(error);
      }
    }

    function relayPart(relay) {
      const state = relay.running ? "running" : relay.installed ? "stopped" : "missing";
      const start = h("button", { type: "button", class: "chip", text: t("settings.relay.start") });
      start.addEventListener("click", async () => {
        start.disabled = true;
        try {
          paintAdvanced(await call("relay", { action: "start" }));
        } catch (error) {
          start.disabled = false;
          showError(error);
        }
      });
      return part(
        "noise",
        t("settings.relay"),
        h(
          "div",
          { class: "list__item list__item--tight" },
          h("span", { class: `dot dot--${state}`, "aria-hidden": "true" }),
          h(
            "div",
            { class: "list__text" },
            h("div", { class: "list__label", text: t(`settings.relay.${state}`) }),
            h("div", { class: "list__hint", text: state === "missing" ? t("settings.relay.install") : t("settings.relay.lead", { version: relay.version || "?" }) }),
          ),
          state === "stopped" ? start : null,
        ),
      );
    }

    function checkPart() {
      const results = h("div");
      const button = h("button", { type: "button", class: "button button--quiet button--wide" }, icon("pulse"), t("settings.check"));
      button.addEventListener("click", async () => {
        button.disabled = true;
        clear(results);
        results.append(wait(t("settings.check.running")));
        try {
          const { checks } = await call("check");
          clear(results);
          const order = { fail: 0, warn: 1 };
          const problems = checks.filter((check) => check.status !== "ok").sort((a, b) => order[a.status] - order[b.status]);
          const fine = checks.filter((check) => check.status === "ok");
          results.append(
            ...(problems.length ? problems.map(checkRow) : [h("p", { class: "notice notice--ok", text: t("settings.check.allGood") })]),
            fine.length ? h("details", { class: "checks-ok" }, h("summary", { text: t("settings.check.fine", { n: fine.length }) }), fine.map(checkRow)) : "",
          );
        } catch (error) {
          clear(results);
          showError(error);
        } finally {
          button.disabled = false;
        }
      });
      return part("pulse", t("settings.check.title"), h("p", { class: "muted small", text: t("settings.check.lead") }), button, results);
    }

    return [h("h2", { class: "section-title", text: t("settings.advanced") }), disclosure];
  }

  function paint() {
    clear(body);
    for (const stop of stops.splice(0)) stop();
    body.append(...petSection(), ...camerasSection(), ...brainsSection(), ...privacySection(), ...alertsSection(), ...devicesSection(), ...advancedSection());
    paintBar();
  }

  async function load() {
    try {
      saved = await call("settings");
      draft = structuredClone(saved);
      paint();
    } catch (error) {
      showError(error);
    }
  }

  // The engine's view of what this screen does not edit itself (keys, cameras, alerts), keeping unsaved edits.
  async function refreshSettings() {
    try {
      const fresh = await call("settings");
      const edits = changes();
      saved = fresh;
      draft = structuredClone(fresh);
      for (const key of ["pet_name", "persona", "language", "volume", "babble", "quiet_hours", "brains"]) {
        if (key in edits) draft[key] = structuredClone(edits[key]);
      }
      for (const edit of edits.cameras || []) {
        const camera = draft.cameras.find((item) => item.name === edit.name);
        if (camera) camera.room = edit.room;
      }
      paint();
    } catch (error) {
      showError(error);
    }
  }

  load();
  return {
    el,
    stop() {
      for (const stop of stops.splice(0)) stop();
    },
  };
}
