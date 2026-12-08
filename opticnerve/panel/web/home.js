// Home: how the pet is now, its picture, the three modes, talking to it, the last things that happened.

import { ApiError, call, clear, clock, confirmSheet, dayOf, face, fetchBlob, h, icon, session, sheet, showError, t, toast, upload, weekday } from "./ui.js";
import { entryRow } from "./today.js";

const STATE_SECONDS = 4;
const FRAME_SECONDS = 0.7;
const MOVE_SECONDS = 0.25;
const HOME_MODES = [
  ["companion", "heart"],
  ["guardian", "shield"],
  ["privacy", "eyeoff"],
];

// The conversation stays while this page is open, across sections.
const chatLog = [];

export function render({ navigate }) {
  let state = null;
  let camera = null;
  let stopped = false;
  let moverOpen = false;
  const timers = [];
  const stops = [];

  const faceSlot = h("div");
  const name = h("h1", { class: "hello__name", text: session.vars.pet });
  const status = h("p", { class: "hello__status" });
  const settingsButton =
    session.me.viewer.role === "owner"
      ? h("a", { class: "icon-button hello__settings", href: "#/settings", "aria-label": t("nav.settings") }, icon("settings"))
      : null;
  const hello = h("header", { class: "hello" }, faceSlot, h("div", { class: "hello__text" }, name, status), settingsButton);

  const cameraChips = h("div", { class: "chips cameras", role: "group" });
  const picture = h("div", { class: "picture" });
  const mover = h("div", { class: "card", hidden: true });
  const modes = h("div", { class: "modes", role: "group" });
  const modeNote = h("p", { class: "mode-note" });
  const left = h("div", { class: "home__left" }, cameraChips, picture, mover, modes, modeNote);

  const talk = talkCard();
  const recentList = h("ul", { class: "timeline" });
  const recent = h(
    "section",
    { class: "card" },
    h("h2", { class: "card__title" }, h("span", { class: "grow", text: t("home.recent") }), h("a", { class: "link small", href: "#/today", text: t("home.seeDay") })),
    recentList,
  );
  const right = h("div", { class: "home__right" }, talk.el, recent);
  const el = h("div", { class: "view view--home" }, hello, left, right);

  const modeButtons = HOME_MODES.map(([mode, glyph]) =>
    h(
      "button",
      {
        type: "button",
        class: `mode mode--${mode}`,
        "aria-pressed": "false",
        onclick: () => setMode(mode),
      },
      h("span", { class: "mode__icon" }, icon(glyph)),
      h("span", { text: t(`mode.${mode}`) }),
    ),
  );
  modes.append(...modeButtons);

  async function setMode(mode) {
    if (state?.mode === mode) return;
    try {
      paint(await call("set_mode", { mode }));
    } catch (error) {
      showError(error);
    }
  }

  function statusText() {
    const lines = [t(`status.${state.mode}`)];
    if (state.away_until) {
      lines.push(t("status.away", { day: t("days.long")[weekday(dayOf(state.away_until))], time: clock(state.away_until) }));
    } else {
      if (state.mode_by === "person" && state.mode_person) lines.push(t("status.byPerson", { name: state.mode_person }));
      const next = state.next_change;
      if (next) {
        const today = state.now ? dayOf(state.now) : dayOf(next.at);
        const mode = t(`mode.${next.mode}`).toLowerCase();
        lines.push(
          dayOf(next.at) === today
            ? t("status.next", { time: clock(next.at), mode })
            : t("status.nextDay", { day: t("days.long")[weekday(dayOf(next.at))], time: clock(next.at), mode }),
        );
      }
    }
    if (state.game) lines.push(t("status.game"));
    else if (state.talking) lines.push(t("status.talking"));
    return lines.join(" ");
  }

  function paint(next) {
    state = next;
    clear(faceSlot);
    faceSlot.append(face(state.mode));
    status.textContent = statusText();
    for (const [index, [mode]] of HOME_MODES.entries()) modeButtons[index].setAttribute("aria-pressed", String(state.mode === mode));
    modeNote.textContent = t(`mode.${state.mode}.hint`);

    if (!camera || !state.cameras.some((item) => item.name === camera)) camera = state.cameras[0]?.name ?? null;
    paintChips();
    paintPicture();
    talk.setVisible(state.chat);
    clear(recentList);
    if (state.recent.length) for (const entry of state.recent) recentList.append(entryRow(entry));
    else recentList.append(h("li", { class: "empty", text: t("home.quietDay") }));
  }

  // Rebuilt only when the cameras or the choice change, so a refresh never swaps a chip being tapped.
  let chipsShown = "";

  function paintChips() {
    const key = JSON.stringify([camera, state.cameras.map((item) => [item.name, item.room])]);
    if (key === chipsShown) return;
    chipsShown = key;
    clear(cameraChips);
    cameraChips.hidden = state.cameras.length < 2;
    for (const item of state.cameras) {
      cameraChips.append(
        h("button", {
          type: "button",
          class: "chip",
          "aria-pressed": String(item.name === camera),
          text: item.room || item.name,
          onclick: () => {
            camera = item.name;
            moverOpen = false;
            paint(state);
          },
        }),
      );
    }
  }

  // ---------- The picture ----------

  let image = null;
  let imageUrl = "";
  let shownCamera = null;
  let rest = null;

  function current() {
    return state?.cameras.find((item) => item.name === camera) ?? null;
  }

  function paintPicture() {
    const cam = current();
    const live = Boolean(cam?.picture);
    if (live && (!image || shownCamera !== camera)) {
      clear(picture);
      image = h("img", { alt: cam.room || cam.name });
      shownCamera = camera;
      rest = null;
      const badge = h("div", { class: "picture__badge" }, h("span", { class: "picture__dot" }), `${t("home.live")} · ${cam.room || cam.name}`);
      const move = cam.can_move
        ? h("button", { type: "button", class: "picture__move", onclick: () => toggleMover() }, icon("move", "icon--s"), t("home.move"))
        : null;
      picture.append(image, badge, move);
    } else if (!live) {
      const key = cam ? `${state.mode}:${cam.camera_privacy}` : "none";
      if (!rest || rest.dataset.key !== key) {
        clear(picture);
        image = null;
        shownCamera = null;
        const lines =
          state.mode === "privacy"
            ? [h("p", { text: t("home.closedEyes") }), cam?.camera_privacy ? h("p", { class: "small", text: t("home.lensCovered") }) : null]
            : [h("p", { text: t("home.offline") })];
        rest = h("div", { class: "picture__rest", "data-key": key }, face(state.mode === "privacy" ? "privacy" : "quiet", true), lines);
        picture.append(rest);
      }
      if (moverOpen) toggleMover(false);
    }
  }

  async function frameLoop() {
    while (!stopped) {
      const started = performance.now();
      if (image && !document.hidden && current()?.picture) {
        try {
          const asked = camera;
          const blob = await fetchBlob(`/api/frame?camera=${encodeURIComponent(asked)}`);
          if (stopped) break;
          // A frame that left before switching cameras belongs to the previous one.
          if (image && camera === asked) {
            const url = URL.createObjectURL(blob);
            image.src = url;
            if (imageUrl) URL.revokeObjectURL(imageUrl);
            imageUrl = url;
          }
        } catch {
          // The next state poll tells whether the camera went away.
        }
      }
      const wait = Math.max(150, FRAME_SECONDS * 1000 - (performance.now() - started));
      await new Promise((resolve) => timers.push(setTimeout(resolve, wait)));
    }
  }

  // ---------- Steering the head ----------

  function toggleMover(open = !moverOpen) {
    moverOpen = open;
    mover.hidden = !open;
    clear(mover);
    if (!open) return;
    const owner = session.me.viewer.role === "owner";
    const spots = h("div", { class: "spots" });
    const head = h("div", { class: "spots__head" });
    let items = [];
    let editing = false;
    // The owner saves where the head is now as a spot of this camera, and deletes the ones saved that way.
    const paintSpots = () => {
      clear(head);
      clear(spots);
      head.append(h("span", { class: "list__label small muted grow", text: t("home.spots") }));
      if (owner && items.some((spot) => spot.preset)) {
        head.append(
          h(
            "button",
            {
              type: "button",
              class: `icon-button${editing ? " icon-button--on" : ""}`,
              "aria-label": editing ? t("home.spots.editDone") : t("home.spots.edit"),
              "aria-pressed": String(editing),
              onclick: () => {
                editing = !editing;
                paintSpots();
              },
            },
            icon(editing ? "check" : "trash", "icon--s"),
          ),
        );
      }
      if (!items.length && !owner) spots.append(h("p", { class: "muted small", text: t("home.noSpots") }));
      for (const spot of items) {
        if (editing) {
          spots.append(
            spot.preset
              ? h("button", { type: "button", class: "chip chip--remove", "aria-label": t("home.spots.delete", { name: spot.name }), onclick: () => deleteSpot(spot) }, spot.name, icon("close", "icon--s"))
              : h("span", { class: "chip chip--off", text: spot.name }),
          );
        } else {
          spots.append(h("button", { type: "button", class: "chip", text: spot.name, onclick: () => call("go_to_spot", { camera, spot: spot.id }).catch(showError) }));
        }
      }
      if (owner && !editing) spots.append(h("button", { type: "button", class: "chip chip--add", onclick: saveSpot }, icon("plus", "icon--s"), t("home.spots.save")));
    };
    const saveSpot = () => {
      const name = h("input", { type: "text", class: "input", maxlength: 24, placeholder: t("home.spots.namePlaceholder"), "aria-label": t("home.spots.name") });
      const save = h("button", { type: "button", class: "button", text: t("common.save"), disabled: true });
      name.addEventListener("input", () => (save.disabled = !name.value.trim()));
      sheet((close) => {
        const submit = async () => {
          if (!name.value.trim() || save.disabled) return;
          save.disabled = true;
          try {
            items = await call("save_spot", { camera, name: name.value.trim() });
            close();
            toast(t("home.spots.saved"));
            paintSpots();
          } catch (error) {
            save.disabled = false;
            // The only refusal a typed name can get here is a name already in use.
            if (error instanceof ApiError && error.code === "invalid") toast(t("home.spots.taken"), true);
            else showError(error);
          }
        };
        save.addEventListener("click", submit);
        name.addEventListener("keydown", (event) => event.key === "Enter" && submit());
        return [
          h("h2", { class: "sheet__title", text: t("home.spots.name") }),
          h("p", { class: "sheet__lead", text: t("home.spots.nameLead") }),
          name,
          h("div", { class: "sheet__actions" }, h("button", { type: "button", class: "button button--quiet", text: t("common.cancel"), onclick: close }), save),
        ];
      });
    };
    const deleteSpot = async (spot) => {
      const sure = await confirmSheet({ title: t("home.spots.delete", { name: spot.name }), lead: t("home.spots.deleteLead"), confirm: t("common.delete"), danger: true });
      if (!sure) return;
      try {
        items = await call("delete_spot", { camera, spot: spot.id });
        editing = items.some((item) => item.preset) && editing;
        toast(t("home.spots.deleted"));
        paintSpots();
      } catch (error) {
        showError(error);
      }
    };
    mover.append(
      h("h2", { class: "card__title" }, icon("move"), h("span", { class: "grow", text: t("home.move") }), h("button", { type: "button", class: "link small", text: t("home.moveDone"), onclick: () => toggleMover(false) })),
      h("div", { class: "mover" }, joystick(), h("div", { class: "spots__box" }, head, spots)),
    );
    call("spots", { camera })
      .then((list) => {
        items = list;
        paintSpots();
      })
      .catch(showError);
  }

  function joystick() {
    const knob = h("div", { class: "pad__knob" });
    const pad = h(
      "div",
      { class: "pad", role: "application", "aria-label": t("home.move") },
      ["up", "down", "left", "right"].map((side) => h("span", { class: `pad__arrow pad__arrow--${side}` }, icon("up", "icon--s"))),
      knob,
    );
    let vector = [0, 0];
    let timer = 0;
    const send = () => {
      const [pan, tilt] = vector;
      if (Math.hypot(pan, tilt) < 0.15) return;
      call("move", { camera, pan, tilt }).catch((error) => {
        release();
        showError(error);
      });
    };
    const place = (event) => {
      const box = pad.getBoundingClientRect();
      const radius = box.width / 2 - 20;
      let x = event.clientX - (box.left + box.width / 2);
      let y = event.clientY - (box.top + box.height / 2);
      const length = Math.hypot(x, y);
      if (length > radius) {
        x = (x / length) * radius;
        y = (y / length) * radius;
      }
      knob.style.transform = `translate(${x}px, ${y}px)`;
      vector = [Number((x / radius).toFixed(2)), Number((-y / radius).toFixed(2))];
    };
    const release = () => {
      clearInterval(timer);
      timer = 0;
      vector = [0, 0];
      pad.classList.remove("pad--active");
      knob.style.transform = "";
    };
    pad.addEventListener("pointerdown", (event) => {
      pad.setPointerCapture(event.pointerId);
      pad.classList.add("pad--active");
      place(event);
      send();
      clearInterval(timer);
      timer = setInterval(send, MOVE_SECONDS * 1000);
    });
    pad.addEventListener("pointermove", (event) => {
      if (timer) place(event);
    });
    pad.addEventListener("pointerup", release);
    pad.addEventListener("pointercancel", release);
    stops.push(release);
    return pad;
  }

  // ---------- Polling ----------

  async function refresh() {
    try {
      paint(await call("state"));
    } catch (error) {
      if (!state) showError(error);
    }
  }

  refresh().then(() => frameLoop());
  timers.push(setInterval(refresh, STATE_SECONDS * 1000));
  const onVisible = () => {
    if (!document.hidden) refresh();
  };
  document.addEventListener("visibilitychange", onVisible);

  return {
    el,
    stop() {
      stopped = true;
      for (const timer of timers) {
        clearInterval(timer);
        clearTimeout(timer);
      }
      for (const stop of stops) stop();
      talk.stop();
      document.removeEventListener("visibilitychange", onVisible);
      if (imageUrl) URL.revokeObjectURL(imageUrl);
    },
  };
}

// ---------- Talking to the pet ----------

function talkCard() {
  const canRecord = Boolean(window.isSecureContext && navigator.mediaDevices?.getUserMedia && window.MediaRecorder);
  const log = h("div", { class: "talk__log", "aria-live": "polite" });
  const input = h("input", { type: "text", enterkeyhint: "send", autocomplete: "off", placeholder: t("home.talkPlaceholder"), "aria-label": t("home.talkPlaceholder"), maxlength: 500 });
  const button = h("button", { type: "button", class: "composer__button" });
  const hint = h("p", { class: "composer__hint" });
  const el = h("section", { class: "card", hidden: true }, h("h2", { class: "card__title" }, icon("chat"), t("home.talk")), log, h("div", { class: "composer" }, input, button), hint);
  let busy = false;
  let recorder = null;
  let stream = null;
  let pressedAt = 0;

  const paintLog = () => {
    clear(log);
    for (const line of chatLog.slice(-6)) {
      log.append(h("div", { class: `bubble bubble--${line.who}${line.thinking ? " bubble--thinking" : ""}`, text: line.text }));
    }
  };

  const paintButton = () => {
    clear(button);
    const typing = input.value.trim().length > 0;
    if (typing || !canRecord) {
      button.append(icon("send"));
      button.setAttribute("aria-label", t("home.send"));
      button.disabled = busy || !typing;
      hint.textContent = "";
    } else {
      button.append(icon("mic"));
      button.setAttribute("aria-label", t("home.holdToTalk"));
      button.disabled = busy;
      hint.textContent = recorder ? t("home.listening") : t("home.holdToTalk");
    }
  };

  async function say(text) {
    text = text.trim();
    if (!text || busy) return;
    busy = true;
    chatLog.push({ who: "me", text });
    const thinking = { who: "pet", text: t("home.thinking"), thinking: true };
    chatLog.push(thinking);
    paintLog();
    paintButton();
    try {
      const result = await call("chat", { text });
      thinking.text = result.reply;
      thinking.thinking = false;
    } catch (error) {
      chatLog.splice(chatLog.indexOf(thinking), 1);
      showError(error);
    } finally {
      busy = false;
      paintLog();
      paintButton();
    }
  }

  const releaseMic = () => {
    for (const track of stream?.getTracks() ?? []) track.stop();
    stream = null;
  };

  async function startRecording() {
    if (busy || recorder) return;
    pressedAt = performance.now();
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
    } catch {
      toast(t("error.mic"), true);
      return;
    }
    if (!pressedAt) {
      releaseMic();
      return;
    }
    const chunks = [];
    recorder = new MediaRecorder(stream);
    recorder.addEventListener("dataavailable", (event) => chunks.push(event.data));
    recorder.addEventListener("stop", async () => {
      const type = recorder.mimeType;
      const long = performance.now() - pressedAt > 500;
      recorder = null;
      releaseMic();
      button.classList.remove("composer__button--recording");
      paintButton();
      if (!long) return;
      busy = true;
      paintButton();
      try {
        const result = await upload("/api/transcribe", new Blob(chunks, { type }));
        busy = false;
        await say(result.text);
      } catch (error) {
        showError(error);
      } finally {
        busy = false;
        paintButton();
      }
    });
    recorder.start();
    button.classList.add("composer__button--recording");
    paintButton();
  }

  function stopRecording() {
    if (recorder?.state === "recording") recorder.stop();
    else pressedAt = 0;
  }

  input.addEventListener("input", paintButton);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.isComposing) {
      event.preventDefault();
      const text = input.value;
      input.value = "";
      say(text);
    }
  });
  button.addEventListener("click", () => {
    if (input.value.trim()) {
      const text = input.value;
      input.value = "";
      say(text);
    }
  });
  button.addEventListener("pointerdown", (event) => {
    if (input.value.trim() || !canRecord) return;
    event.preventDefault();
    button.setPointerCapture(event.pointerId);
    startRecording();
  });
  button.addEventListener("pointerup", stopRecording);
  button.addEventListener("pointercancel", stopRecording);
  button.addEventListener("contextmenu", (event) => event.preventDefault());

  paintLog();
  paintButton();
  return {
    el,
    setVisible(visible) {
      el.hidden = !visible;
    },
    stop() {
      if (recorder?.state === "recording") recorder.stop();
      releaseMic();
    },
  };
}
