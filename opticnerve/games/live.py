"""One anonymous scoreboard and a game using the running pet's own body."""

from __future__ import annotations

import json
from dataclasses import replace

from .. import paths
from ..errors import ConfigError
from ..panel.control import PanelError
from ..phrases import require_phrase
from . import GAMES
from .engine import EventLog, GameOptions, games_dir
from .red_light import PanTurn, RedLightGame
from .statues import (
    DEFAULT_MAX_DANCE,
    DEFAULT_MIN_DANCE,
    DEFAULT_MUSIC_PROMPT,
    DEFAULT_MUSIC_SECONDS,
    DryRunSpeaker,
    ExternalMusic,
    MusicTrack,
    SpeakerMusic,
    StatuesGame,
    check_music_request,
    generated_music,
)
from .vision import HogPersonDetector


def options_for(game, options, camera):
    if (
        not isinstance(game, str)
        or game not in GAMES
        or not isinstance(options, dict)
        or set(options) - {"camera", "rounds", "kids", "music"}
    ):
        raise PanelError("invalid", "Choose a game and its options.")
    rounds, kids, music = options.get("rounds", 5), options.get("kids", False), options.get("music")
    if type(rounds) is not int or type(kids) is not bool or music not in (None, "camera", "generated"):
        raise PanelError("invalid", "Invalid game options.")
    if music and game != "statues":
        raise PanelError("invalid", "Only Statues plays music.")
    if music and camera.muted:
        raise PanelError("unavailable", "Music needs an active camera speaker.")
    config = GameOptions(rounds=rounds, kids=kids)
    if game == "statues":
        config = replace(config, min_wait=DEFAULT_MIN_DANCE, max_wait=DEFAULT_MAX_DANCE)
    try:
        config.validate()
        if music == "generated":
            if camera.args.dry_run_body:
                raise PanelError("invalid", "Generated music spends credits and needs a real game.")
            check_music_request(camera.config, DEFAULT_MUSIC_PROMPT)
    except ConfigError as exc:
        raise PanelError("invalid", str(exc)) from exc
    return config, music


def dance_track(config):
    return generated_music(config, DEFAULT_MUSIC_PROMPT, DEFAULT_MUSIC_SECONDS, None)


class GameBody:
    """The existing body, with the game's spoken lines also sent to its anonymous scoreboard."""

    def __init__(self, body, events):
        self.body = body
        self.events = events

    def __getattr__(self, name):
        return getattr(self.body, name)

    def phrase(self, name, wait=False):
        self.events.emit("phrase", text=require_phrase(self.body.config, name))
        return self.body.phrase(name, wait=wait)


def play(camera, game, options, music, cancel, update):
    detector = HogPersonDetector()
    events = EventLog(game, write=lambda line: update(json.loads(line)))
    body = GameBody(camera.body, events)
    if game == "red-light":
        controller = RedLightGame(
            body, detector, options, PanTurn(), events=events, require_turn_motion=not camera.args.dry_run_body
        )
    else:
        player = ExternalMusic()
        if music:
            path = paths.data_file("games") / "dance.wav" if music == "camera" else music
            speaker = DryRunSpeaker(events) if camera.args.dry_run_body else body.speaker
            player = SpeakerMusic(speaker, MusicTrack(path, games_dir(), options.max_wait))
        controller = StatuesGame(body, detector, options, player, events=events)
    controller.cancel = cancel
    return controller.run()


class Scoreboard:
    def __init__(self, game, camera, rounds):
        self.data = dict(
            id=game,
            camera=camera,
            state="starting",
            round=0,
            rounds=rounds,
            players=[],
            winners=[],
            lens=False,
            reason=None,
            message=None,
        )
        self.lineup = []

    def update(self, event):
        kind = event["event"]
        players = self.data["players"]
        if kind == "state":
            self.data["state"] = "playing"
            if event["state"] == "round":
                self.data["round"] = event["round"]
                self.lineup = [player for player in players if not player["out"]]
        elif kind == "players":
            self.data["players"] = [{"number": p["player"], "out": False, "score": 0} for p in event["players"]]
        elif kind == "no_players":
            self.data["reason"] = "no_players"
        elif kind == "eliminated" and 0 < event["player"] <= len(self.lineup):
            self.lineup[event["player"] - 1]["out"] = True
        elif kind == "judged":
            for player in self.lineup:
                if not player["out"]:
                    player["score"] += 1
        elif kind == "winner":
            if event["reason"] == "lens-covered":
                self.data["lens"] = True
            else:
                self.data["winners"] = [p["number"] for p in players if not p["out"]]
        if kind == "phrase":
            self.data["message"] = event["text"]
