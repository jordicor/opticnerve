"""The always-on pet behavior engine: cheap senses, a little mood and data-driven rules, no LLM in the loop.

senses   VisionSense / AudioSense turn frames and audio chunks into debounced Events
mood     energy, boredom, social and arousal scalars that drift and react to events
rules    behaviors.json rules validated against the active persona, plus the Arbiter
engine   PetEngine: one event loop, one behavior worker, motion budget, quiet hours,
         optional privacy sleep, hatch and the persistent pet state
"""

from __future__ import annotations
