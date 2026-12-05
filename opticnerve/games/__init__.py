"""Physical party games judged locally by computer vision.

  red_light  "Un, dos, tres, pica pared" / Red Light, Green Light
  statues    Statues (freeze dance)

Timers, rounds, randomness and judging run in code on this machine (never in an
LLM). Players stay anonymous: they are numbered by position, never identified, and
no image is written to disk unless the user asks for a replay.
"""

from __future__ import annotations

from typing import Dict

GAMES: Dict[str, str] = {
    "red-light": (
        "Un, dos, tres, pica pared / Red Light, Green Light: the pet turns away while players advance, "
        "turns back and catches whoever still moves (caught players step out of view); covering the lens wins."
    ),
    "statues": (
        "Statues / freeze dance: dance while the music plays, freeze when it stops; "
        "whoever moves during the freeze is out and steps out of view, the last one standing wins."
    ),
}
