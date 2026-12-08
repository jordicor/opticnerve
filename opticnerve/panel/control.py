"""What the panel's web server asks of the running ``live`` of one place.

The server (``panel/server.py``) knows paired devices, the person each one belongs to, and their role; it
refuses a call the viewer's role does not allow before it reaches the control. The control knows the house
and filters what it returns for that viewer: their own facts and conversations, never another person's.

Every method is called from the server's threads and returns within a second or two, except chat() and
transcribe(), which wait for the brain or the hearing (up to about 30 seconds); a longer task (a game, an
enrollment) runs on the control's own threads and is followed with a status call. Methods return JSON-ready values (dicts, lists, str,
int, float, bool, None). Times are ISO 8601 strings with the place's UTC offset; days are ``YYYY-MM-DD``.
A refusal the page shows to the person raises ``PanelError``; any other exception is a bug (the server
answers 500 and logs it)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Tuple

# How the pet behaves in its place, set by the routine, a person or "away until":
# companion: at home with its people: it plays, talks when spoken to, may greet and chat on its own.
# guardian:  nobody home: it keeps the house (diary, strangers, noises, lights) and never starts talking.
# quiet:     people home who want calm (nights): no sound unless called by its name; it still keeps the house.
# privacy:   eyes and ears closed: the camera's privacy mode when it has one, no frames or audio analyzed,
#            no picture in the panel, the head down; only a person (panel, routine) opens them again.
MODES = ("companion", "guardian", "quiet", "privacy")
ROLES = ("owner", "member")


@dataclass(frozen=True)
class Viewer:
    """The person a paired device belongs to: the owner, or a member of this place."""

    person_id: str
    name: str
    role: str

    @property
    def owner(self) -> bool:
        return self.role == "owner"


class PanelError(Exception):
    """A refusal shown to the person. ``code`` is one of: not_allowed, not_found, busy, invalid, unavailable.
    ``message`` is a short English sentence for the log; the page shows its own text for the code."""

    CODES = ("not_allowed", "not_found", "busy", "invalid", "unavailable")

    def __init__(self, code: str, message: str = "") -> None:
        if code not in self.CODES:
            raise ValueError(f"Unknown panel error code: {code}")
        super().__init__(message or code)
        self.code = code
        self.message = message or code


class PanelControl(Protocol):
    """Implemented by ``live`` for its place (one camera, or every camera of a place)."""

    # Whether loud-sound clips are kept now. The server turns it off as soon as the owner does, so
    # recording and the clips in day() stop without a restart.
    keep_sounds: bool
    # The place's mode now (one of MODES), read by the server before a check that opens the cameras.
    mode: str

    # --- Home ---------------------------------------------------------------------------------------------
    def state(self, viewer: Viewer) -> Dict[str, Any]:
        """The place now. Keys:
        place (str), now (the place's current time, with its UTC offset), pet_name (str), language ("es" | "en"),
        mode (one of MODES), mode_by ("routine" | "person" | "away"), mode_person (name or None),
        next_change ({"at": time, "mode": mode} or None: the routine's next switch),
        away_until (time or None),
        cameras ([{"name", "room", "online": bool, "picture": bool (False in privacy or while offline),
                   "can_move": bool, "camera_privacy": bool (the lens confirmed it closed itself)}]),
        talking (bool: a voice conversation is on), chat (bool: chat() can answer here),
        game (the same dict as game(), or None),
        recent ([up to 3 entries of day() for today, newest first])."""
        ...

    def frame(self, viewer: Viewer, camera: str) -> bytes:
        """The latest picture this camera's live already has, as JPEG, at most a second old.
        PanelError("unavailable") in privacy mode or while the camera is offline."""
        ...

    def set_mode(self, viewer: Viewer, mode: str, until: Optional[str] = None) -> Dict[str, Any]:
        """Switch now, without restarting. Holds until ``until``, or else until the routine's next switch.
        Returns state()."""
        ...

    # --- Routine ------------------------------------------------------------------------------------------
    def routine(self, viewer: Viewer) -> Dict[str, Any]:
        """The week of the place: {"default": mode, "blocks": [{"days": [0..6, Monday is 0],
        "start": "HH:MM", "end": "HH:MM", "mode": mode}], "away_until": time or None}.
        A block whose end is not after its start runs past midnight. Outside every block: "default"."""
        ...

    def set_routine(self, viewer: Viewer, routine: Dict[str, Any]) -> Dict[str, Any]:
        """Replace the week (same shape as routine(), without away_until); PanelError("invalid") for
        overlapping blocks or bad values. Returns routine()."""
        ...

    def set_away(self, viewer: Viewer, until: Optional[str]) -> Dict[str, Any]:
        """Guardian until ``until`` (a future time), or back to the routine now with None. Returns state()."""
        ...

    # --- Looking around -----------------------------------------------------------------------------------
    def spots(self, viewer: Viewer, camera: str) -> List[Dict[str, Any]]:
        """Places the head can turn to: [{"id", "name", "preset": bool}] (the camera's presets, which
        delete_spot can remove, and the house map's spots)."""
        ...

    def save_spot(self, viewer: Viewer, camera: str, name: str) -> List[Dict[str, Any]]:
        """Owner only: keep where the head looks now as a spot called ``name`` (a preset of the camera).
        Returns spots(). PanelError("invalid") for an empty name or one a preset already has, ("busy") while
        the head moves or a game runs, ("unavailable") in privacy mode."""
        ...

    def delete_spot(self, viewer: Viewer, camera: str, spot: str) -> List[Dict[str, Any]]:
        """Owner only: remove a preset among spots(); the house map's spots stay. Returns spots()."""
        ...

    def move(self, viewer: Viewer, camera: str, pan: float, tilt: float) -> None:
        """One short nudge of the head: pan and tilt in -1..1 (direction and strength, from the joystick).
        The pet's own moves wait while a person steers. PanelError("busy") during a game,
        ("unavailable") in privacy mode."""
        ...

    def go_to_spot(self, viewer: Viewer, camera: str, spot: str) -> None:
        """Turn the head to one of spots()."""
        ...

    # --- Talking ------------------------------------------------------------------------------------------
    def chat(self, viewer: Viewer, text: str) -> Dict[str, Any]:
        """A written line from the viewer to the pet; {"reply": str}. The pet answers as itself, with what it
        may tell this person (their own memory and the place's), and keeps the exchange in the place's
        conversations. PanelError("unavailable") when no brain here answers in writing."""
        ...

    def transcribe(self, viewer: Viewer, audio: bytes, content_type: str) -> Dict[str, Any]:
        """Speech recorded in the browser (audio/webm, audio/ogg or audio/wav) to {"text": str}, with the
        place's own hearing. PanelError("unavailable") without one."""
        ...

    # --- The day at home ----------------------------------------------------------------------------------
    def day(self, viewer: Viewer, day: str) -> Dict[str, Any]:
        """{"day": day, "summary": str or None (the night summary, for the morning),
        "entries": [{"at": time, "kind": kind, "text": str, "camera": str or None, "clip": id or None}]},
        oldest first. A mode entry adds "mode" and "by" ("routine", "away" or a person's name); a game
        entry adds "game" (its id). "text" is the English line the house diary keeps. kind is one of: noise, light, dawn, dark, someone, stranger, conversation, mode, game,
        clip. A conversation appears only to the people who took part and to the owner; a clip (a kept loud
        sound) only to the owner and only while the owner keeps them on."""
        ...

    def days(self, viewer: Viewer) -> List[str]:
        """Days with entries for this viewer, newest first."""
        ...

    def clip(self, viewer: Viewer, clip_id: str) -> Tuple[bytes, str]:
        """A kept sound clip and its content type (owner only)."""
        ...

    # --- Games --------------------------------------------------------------------------------------------
    def games(self, viewer: Viewer) -> List[Dict[str, Any]]:
        """[{"id", "music": bool (the game plays music)}]: the page has its own names and drawings."""
        ...

    def start_game(self, viewer: Viewer, game: str, options: Dict[str, Any]) -> Dict[str, Any]:
        """Lend the place's camera to a game: options {"camera": str, "rounds": int, "kids": bool,
        "music": "camera" | "generated" | None}; "generated" makes the music with a paid service.
        PanelError("busy") while another game runs, ("unavailable") in privacy mode. Returns game()."""
        ...

    def game(self, viewer: Viewer) -> Optional[Dict[str, Any]]:
        """The game in play or just ended (for a minute), or None: {"id", "camera", "state": "starting" |
        "playing" | "ended", "round": int, "rounds": int, "players": [{"number": int, "out": bool, "score": int}],
        "winners": [player numbers], "lens": bool (won by reaching the camera), "reason": "no_players" | "failed" | None,
        "message": str or None (what the pet said last, or why the game failed)}."""
        ...

    def stop_game(self, viewer: Viewer) -> Optional[Dict[str, Any]]:
        """End the game now (the head finishes its move first). Returns game()."""
        ...

    # --- Family -------------------------------------------------------------------------------------------
    def start_enrollment(self, viewer: Viewer, name: str, role: str, camera: str) -> Dict[str, Any]:
        """Owner only: add a person who agreed, from this camera's own frames (the person stands in front of
        it, alone). Returns {"job": id}; follow it with enrollment() every second: when nobody asks for a few
        seconds (the page was closed) the job fails and keeps nothing. With the role "owner" and the owner's
        own name it adds the face of an owner paired without one."""
        ...

    def enrollment(self, viewer: Viewer, job: str) -> Dict[str, Any]:
        """{"state": "looking" | "done" | "failed", "progress": 0..1, "person_id": id or None,
        "reason": "no_face" | "several_faces" | "timeout" | "models" | "failed" | None}: "models" when the face
        models are not installed on the computer (`models fetch`)."""
        ...
