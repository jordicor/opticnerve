// Play: the games the pet plays with the family, their few options, and a live scoreboard with a big Stop.

import { call, clear, drawing, face, h, icon, segmented, session, showError, stepper, switchRow, t } from "./ui.js";

const PLAYING_SECONDS = 1;
const IDLE_SECONDS = 5;

// Little round players, like the pet itself.
function buddy(x, y, color, { lean = 0, arms = "down" } = {}) {
  const armPaths = {
    down: `M${x - 17} ${y + 4}l-9 14M${x + 17} ${y + 4}l9 14`,
    up: `M${x - 16} ${y - 2}l-12 -16M${x + 16} ${y - 2}l12 -16`,
    run: `M${x - 17} ${y + 2}l-12 -6M${x + 17} ${y + 4}l10 12`,
  }[arms];
  return [
    "g",
    { transform: `rotate(${lean} ${x} ${y + 30})` },
    ["path", { d: armPaths, stroke: color, "stroke-width": 6, "stroke-linecap": "round", fill: "none" }],
    ["path", { d: `M${x - 7} ${y + 26}v12M${x + 7} ${y + 26}v12`, stroke: color, "stroke-width": 6, "stroke-linecap": "round" }],
    ["rect", { x: x - 19, y: y - 22, width: 38, height: 50, rx: 19, fill: color }],
    ["circle", { cx: x - 6, cy: y - 6, r: 3, fill: "#2a1a12" }],
    ["circle", { cx: x + 6, cy: y - 6, r: 3, fill: "#2a1a12" }],
    ["circle", { cx: x - 12, cy: y + 3, r: 3, fill: "#fff", opacity: 0.4 }],
    ["circle", { cx: x + 12, cy: y + 3, r: 3, fill: "#fff", opacity: 0.4 }],
  ];
}

const ART = {
  "red-light": () =>
    drawing("0 0 320 150", [
      ["ellipse", { cx: 160, cy: 140, rx: 135, ry: 7, fill: "#000", opacity: 0.06 }],
      ["rect", { x: 236, y: 92, width: 8, height: 48, rx: 4, fill: "#6d5a50" }],
      ["rect", { x: 214, y: 12, width: 52, height: 88, rx: 22, fill: "#3b2f2a" }],
      ["circle", { cx: 240, cy: 36, r: 19, fill: "#ff5a4a", opacity: 0.25 }],
      ["circle", { cx: 240, cy: 36, r: 11, fill: "#ff5a4a" }],
      ["circle", { cx: 240, cy: 64, r: 11, fill: "#4c6b55" }],
      buddy(80, 92, "#e8775a", { arms: "up" }),
      buddy(146, 94, "#7a72c4", { lean: 8, arms: "run" }),
    ]),
  statues: () =>
    drawing("0 0 320 150", [
      ["ellipse", { cx: 160, cy: 140, rx: 135, ry: 7, fill: "#000", opacity: 0.06 }],
      ["path", { d: "M230 34v34", stroke: "#7a72c4", "stroke-width": 5, "stroke-linecap": "round" }],
      ["path", { d: "M230 34l20-6v28", stroke: "#7a72c4", "stroke-width": 5, "stroke-linecap": "round", "stroke-linejoin": "round", fill: "none" }],
      ["ellipse", { cx: 224, cy: 70, rx: 8, ry: 6, fill: "#7a72c4" }],
      ["ellipse", { cx: 244, cy: 58, rx: 8, ry: 6, fill: "#7a72c4" }],
      ["path", { d: "M268 62v26", stroke: "#3d7d8f", "stroke-width": 5, "stroke-linecap": "round" }],
      ["ellipse", { cx: 262, cy: 90, rx: 8, ry: 6, fill: "#3d7d8f" }],
      buddy(92, 92, "#3d7d8f", { lean: -10, arms: "up" }),
      buddy(164, 94, "#e8775a", { arms: "run" }),
    ]),
};

export function render() {
  let state = null;
  let game = null;
  let dismissed = null;
  let stopped = false;
  let timer = 0;
  let cards = null;
  const lastOptions = {};
  const content = h("div");
  const el = h("div", { class: "view" }, h("div", { class: "view__head" }, h("h1", { class: "view__title", text: t("play.title") })), content);

  function paintCards(games) {
    const key = `${state.mode === "privacy"}:${state.cameras.length}:${games.map((item) => item.id).join()}`;
    if (cards === key) return;
    cards = key;
    clear(content);
    if (state.mode === "privacy") content.append(h("p", { class: "view__lead", text: t("play.privacy") }));
    content.append(h("div", { class: "games" }, games.map(card)));
  }

  function card(item) {
    lastOptions[item.id] ??= { camera: state.cameras[0]?.name, rounds: 5, kids: false, music: item.music ? "camera" : null };
    const options = lastOptions[item.id];
    const parts = [
      h("div", { class: "list__item" }, h("div", { class: "list__text" }, h("div", { class: "list__label", text: t("play.rounds") })), stepper(options.rounds, 1, 10, (value) => (options.rounds = value))),
      switchRow({ label: t("play.kids"), hint: t("play.kids.hint"), checked: options.kids, onchange: (value) => (options.kids = value) }),
    ];
    if (item.music) {
      const note = h("p", { class: "list__hint" });
      const explain = (music) => {
        note.textContent = music === "generated" ? t("play.music.generatedHint") : music === null ? t("play.music.otherHint") : "";
        note.hidden = !note.textContent;
      };
      explain(options.music);
      parts.push(
        h(
          "div",
          { class: "list__item" },
          h(
            "div",
            { class: "list__text" },
            h("div", { class: "list__label", text: t("play.music") }),
            h("div", { class: "field" }),
            segmented(
              [
                ["camera", t("play.music.camera")],
                ["generated", t("play.music.generated")],
                ["other", t("play.music.other")],
              ],
              options.music ?? "other",
              (value) => {
                // No music from the engine: the family plays it on their own device and the pet calls the stops.
                options.music = value === "other" ? null : value;
                explain(options.music);
              },
            ),
            note,
          ),
        ),
      );
    }
    if (state.cameras.length > 1) {
      parts.push(
        h(
          "div",
          { class: "list__item" },
          h(
            "div",
            { class: "list__text" },
            h("div", { class: "list__label", text: t("play.camera") }),
            h("div", { class: "field" }),
            segmented(
              state.cameras.map((camera) => [camera.name, camera.room || camera.name]),
              options.camera,
              (value) => (options.camera = value),
            ),
          ),
        ),
      );
    }
    const start = h("button", { type: "button", class: "button button--wide", text: t("play.start"), disabled: state.mode === "privacy" }, icon("play"));
    start.addEventListener("click", () => begin(item.id, options));
    return h(
      "article",
      { class: `card game-card game-card--${item.id}` },
      h("div", { class: "game-card__art" }, ART[item.id]?.() ?? null),
      h(
        "div",
        { class: "game-card__body" },
        h("h2", { class: "game-card__name", text: t(`play.${item.id}`) }),
        h("p", { class: "game-card__about", text: t(`play.${item.id}.about`) }),
        h("div", { class: "list" }, parts),
        h("div", { class: "sheet__actions" }, start),
      ),
    );
  }

  async function begin(id, options) {
    lastOptions[id] = options;
    dismissed = null;
    try {
      game = await call("start_game", { game: id, options });
      paintGame();
      schedule();
    } catch (error) {
      showError(error);
    }
  }

  function playerName(number) {
    return t("play.player", { n: number });
  }

  function result() {
    if (game.lens) return t("play.winner.lens");
    if (game.winners.length === 1) return t("play.winner", { name: playerName(game.winners[0]) });
    if (game.winners.length) return t("play.winners", { names: new Intl.ListFormat(session.language, { type: "conjunction" }).format(game.winners.map(playerName)) });
    if (game.reason === "no_players") return t("play.noPlayers");
    if (game.reason === "failed") return t("play.failed");
    return t("play.noWinner");
  }

  function playersBoard(ended) {
    return h(
      "div",
      { class: "players" },
      game.players.map((player) =>
        h(
          "div",
          { class: `player${player.out ? " player--out" : ""}${ended && game.winners.includes(player.number) ? " player--winner" : ""}` },
          h("div", { class: "player__score", text: player.score }),
          h("div", { text: player.out ? `${playerName(player.number)} · ${t("play.out")}` : playerName(player.number) }),
        ),
      ),
    );
  }

  const roundText = () => (game.state === "starting" || !game.round ? t("play.starting") : t("play.round", { round: game.round, rounds: game.rounds }));
  const messageText = () => game.message || (game.players.length ? "" : t("play.waitingPlayers"));

  // The board is rebuilt only when the game or its phase changes: a refresh never replaces the Stop
  // or Again button under a finger that is pressing it.
  let shown = null;

  function paintGame() {
    const ended = game.state === "ended";
    const key = `${game.id}|${game.camera}|${ended}`;
    if (shown?.key === key && shown.board.isConnected) {
      if (!ended) {
        shown.round.textContent = roundText();
        shown.message.textContent = messageText();
        const players = playersBoard(false);
        shown.players.replaceWith(players);
        shown.players = players;
      }
      return;
    }
    cards = null;
    clear(content);
    const players = playersBoard(ended);
    const board = h("section", { class: "card score" }, h("div", { class: "score__face" }, face("companion", true)));
    shown = { key, board, players };
    if (ended) {
      board.append(
        (() => {
          const text = result();
          return h("div", { class: text.length > 40 ? "trophy trophy--long" : "trophy" }, text);
        })(),
        players,
        h(
          "div",
          { class: "sheet__actions" },
          h("button", {
            type: "button",
            class: "button button--quiet",
            text: t("play.back"),
            onclick: () => {
              dismissed = game;
              game = null;
              refresh();
            },
          }),
          h("button", { type: "button", class: "button", text: t("play.again"), onclick: () => begin(game.id, lastOptions[game.id] ?? { camera: game.camera, rounds: game.rounds, kids: false, music: null }) }),
        ),
      );
    } else {
      shown.round = h("div", { class: "score__round", text: roundText() });
      shown.message = h("p", { class: "score__message", text: messageText() });
      board.append(shown.round, shown.message, players);
      const stop = h("button", { type: "button", class: "button button--stop button--wide" }, icon("stop", "icon--l"), t("play.stop"));
      stop.addEventListener("click", async () => {
        stop.disabled = true;
        try {
          game = await call("stop_game");
          if (game) paintGame();
          else refresh();
        } catch (error) {
          stop.disabled = false;
          showError(error);
        }
      });
      board.append(stop);
    }
    content.append(h("div", { class: "games-play" }, board));
  }

  function sameGame(a, b) {
    return a && b && a.id === b.id && a.camera === b.camera && a.state === b.state && a.winners.join() === b.winners.join() && a.lens === b.lens;
  }

  async function refresh() {
    try {
      const [nextState, nextGame] = await Promise.all([call("state"), call("game")]);
      if (stopped) return;
      state = nextState;
      if (nextGame && !(dismissed && sameGame(dismissed, nextGame))) {
        game = nextGame;
        paintGame();
      } else if (!game || game.state === "ended") {
        game = null;
        paintCards(await call("games"));
      }
    } catch (error) {
      showError(error);
    }
    schedule();
  }

  function schedule() {
    clearTimeout(timer);
    if (stopped) return;
    const playing = game && game.state !== "ended";
    timer = setTimeout(refresh, (playing ? PLAYING_SECONDS : IDLE_SECONDS) * 1000);
  }

  refresh();
  return {
    el,
    stop() {
      stopped = true;
      clearTimeout(timer);
    },
  };
}
