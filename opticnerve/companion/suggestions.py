"""Suggestion pictures: the AI shows on the phone what it suggests (a pose, where to stand, a better spot).

An image model edits a fresh Pocket still, or a view of the surroundings map, keeping the same person, place and
light. Drawing takes seconds, so it runs beside the conversation. Its completion reaches the model through
a later note or the pending function result. Stills and pictures stay in memory.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from ..errors import ConfigError
from ..image_edit import ImageEditor, as_jpeg
from ..realtime import ToolSpec
from ..realtime.tools import TOOL_ERRORS
from ..tool_args import string_arg

MAX_INSTRUCTION_CHARS = 600
# Longest side of the picture sent to the phone: enough for its screen, small enough for one message.
SHOWN_SIDE = 1600
PROMPT = (
    "Edit the first photo to show a filming suggestion: {instruction}\n"
    "Keep it the same real photo: the same people (faces, hair, bodies, clothes), the same place and background, "
    "the same camera position, lens and framing, and the same light and colors. Change only what the suggestion "
    "asks for: a pose, or where someone sits or stands. It must look like a real photo taken by this same camera. "
    "Add no text, labels, arrows, frames or other graphics."
)
REFERENCE = (
    "\nThe second photo is the camera's current view: anyone the suggestion places in the first photo who appears "
    "in it must look exactly like they do there."
)

SHOW_SUGGESTION = ToolSpec(
    "show_suggestion",
    "Make a photo-like picture of what you suggest and show it on the phone's screen: how to sit, stand or pose, "
    "where to place themselves, or which spot of the place works better. An image model edits a fresh Pocket "
    "still, keeping the same person, place and light. For a spot elsewhere in the surroundings map, pass its "
    "scan_id and view_id: that view is edited and the current still shows who to put there. Make one when they "
    "ask to see a suggestion; when a picture would clearly help more than words, offer it in one short sentence "
    "and make it only after a yes. It takes about 10 to 40 seconds: say in a few words that you are preparing it "
    "and go on with the conversation. A later note tells you when it is on the screen or why it failed: never say "
    "it is there before that note. One at a time. It is a generated illustration, not a photo of what is there.",
    {
        "type": "object",
        "properties": {
            "instruction": {
                "type": "string",
                "maxLength": MAX_INSTRUCTION_CHARS,
                "description": "What the picture shows, concretely: who, the pose or place, which way they face. "
                "For example: the same woman sitting on the left end of the bench, turned slightly toward the "
                "camera, hands resting on her knees.",
            },
            "scan_id": {"type": "string", "description": "Only for a view of the surroundings map: its scan_id."},
            "view_id": {"type": "string", "description": "Only with scan_id: the view to edit, from camera_places."},
        },
        "required": ["instruction"],
    },
)


def instruction_arg(args: dict) -> str:
    text = " ".join(string_arg(args, "instruction").split())
    if not text or len(text) > MAX_INSTRUCTION_CHARS:
        raise ConfigError(f"Describe the suggestion in 1 to {MAX_INSTRUCTION_CHARS} characters")
    return text


class Suggestions:
    """One conversation's suggestion pictures, one at a time, drawn by the image model the owner chose."""

    def __init__(self, editor: ImageEditor, show: Callable[[bytes], dict]):
        self.editor = editor
        self._show = show
        self._lock = threading.Lock()
        self._busy = self._closed = False

    def start(
        self,
        instruction: str,
        images: list[bytes],
        check_vision: Callable[[], None],
        notify: Callable[[str, bool], None],
    ) -> dict:
        """Draw in the background and put the picture on the phone; ``notify`` tells the model how it went."""
        with self._lock:
            if self._closed:
                raise ConfigError("This camera conversation has ended")
            if self._busy:
                raise ConfigError("A suggestion picture is still being made: wait for its note before asking another")
            self._busy = True
        threading.Thread(
            target=self._draw, args=(instruction, images, check_vision, notify), name="opticnerve-suggestion", daemon=True
        ).start()
        return {"suggestion": "preparing", "image_model": f"{self.editor.provider} {self.editor.model}"}

    def close(self) -> None:
        """The conversation ended: a picture still being drawn is dropped."""
        with self._lock:
            self._closed = True

    def _open(self) -> bool:
        with self._lock:
            return not self._closed

    def _draw(self, instruction, images, check_vision, notify) -> None:
        started = time.monotonic()
        try:
            # Image sharing may have been turned off since the still was taken: then nothing leaves.
            check_vision()
            prompt = PROMPT.format(instruction=instruction) + (REFERENCE if len(images) > 1 else "")
            picture = as_jpeg(self.editor.edit(images, prompt), SHOWN_SIDE)
            if not self._open():
                return self._finish(None, notify)
            shown = self._show(picture)
        except TOOL_ERRORS as exc:
            return self._finish(failed(exc), notify)
        except Exception as exc:
            # A bug: the model still hears that it failed, and the traceback reaches the server's log.
            self._finish(failed(exc), notify)
            raise
        self._finish(
            f"[The suggestion picture is now on the phone's screen ({shown['width']}x{shown['height']}, made in "
            f"{time.monotonic() - started:.0f} s). Tell them in one short sentence what to look at in it.]",
            notify,
            ok=True,
        )

    def _finish(self, note: str | None, notify: Callable[[str, bool], None], *, ok: bool = False) -> None:
        with self._lock:
            self._busy = False
            closed = self._closed
        if note is not None and not closed:
            notify(note, ok)


def failed(error: BaseException) -> str:
    reason = str(error) or type(error).__name__
    return f"[The suggestion picture could not be made: {reason}. Tell them in one short sentence; try again only if they ask.]"
