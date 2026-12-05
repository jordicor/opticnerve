"""Tool descriptions for the conversation's temporary surroundings map."""

from ..realtime import ToolSpec
from .scene import MAX_LABELS

SCENE_TOOLS = frozenset({"camera_scan", "camera_tag_places", "camera_places", "camera_look_at_place"})
SCENE_MOVES = frozenset({"camera_scan", "camera_look_at_place"})


def scene_tools() -> list[ToolSpec]:
    identity = {"type": "string", "description": "The exact scan_id returned by camera_scan or camera_places."}
    return [
        ToolSpec(
            "camera_scan",
            "On the user's request, scan the surroundings for landmarks and potential filming spots. First say "
            "you will turn the camera and ask them to keep its support still. Takes about 30-60 seconds, stops "
            "native following through manual movement, and returns to the starting framing on success. Requires "
            "1x zoom and FT (Selfie) off; do not silently change those settings. Six level views cover the usable "
            "pan travel, not all 360 degrees or the floor. Returns one numbered overview image and a scan_id. "
            "Immediately label useful visible places with camera_tag_places; do not merely promise to label them. "
            "There is no extra labeling model: you inspect this overview. No other tools while scanning. "
            "Stop with camera_stop. The map stays in RAM for this conversation, at most 15 minutes. "
            "If interrupted or failed, the camera stops where it is; do not claim it returned to the start.",
            {"type": "object", "properties": {}},
        ),
        ToolSpec(
            "camera_tag_places",
            "Label the latest scan's overview. Replaces that scan's labels atomically. Use brief English names "
            "for visible landmarks (tree, bench, doorway), possible standing areas, useful backgrounds, visible "
            "light or noise-source clues. A note describes visible reasons or limitations for filming, never "
            "measured quietness, invented distance, or a guaranteed walking route. Pick the clearest view of "
            "each thing instead of duplicating it across views. Box every person as just 'person' with an empty "
            "note, and screens too: these are excluded as orientation anchors. People never become saved places. "
            "Use box_2d [ymin,xmin,ymax,xmax], 0..1000 relative to the actual photo inside its numbered tile, "
            "excluding the header and black padding. Never identify or describe people. No image is sent by this tool.",
            {
                "type": "object",
                "properties": {
                    "scan_id": identity,
                    "items": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": MAX_LABELS,
                        "items": {
                            "type": "object",
                            "properties": {
                                "view_id": {"type": "string", "description": "Number printed above the source photo."},
                                "label": {"type": "string", "description": "Short English label, at most 40 characters."},
                                "box_2d": {
                                    "type": "array",
                                    "items": {"type": "number", "minimum": 0, "maximum": 1000},
                                    "minItems": 4,
                                    "maxItems": 4,
                                },
                                "note": {
                                    "type": "string",
                                    "description": "Visible filming considerations, at most 240 characters. Empty for people.",
                                },
                            },
                            "required": ["view_id", "label", "box_2d", "note"],
                        },
                    },
                },
                "required": ["scan_id", "items"],
            },
        ),
        ToolSpec(
            "camera_places",
            "Read this conversation's labeled surroundings and their source views, or clear them with clear=true. "
            "Directions describe historical view centers relative to the camera at scan start, not exact object "
            "bearings or the person's left/right. They are not current placement guidance. Revisit a chosen place "
            "with camera_look_at_place first. Clear and rescan whenever the user moves the support, changes the "
            "lens/mode, or asks to discard the map. Reading does not move or take a picture.",
            {
                "type": "object",
                "properties": {"clear": {"type": "boolean", "description": "Default false. True discards this map."}},
            },
        ),
        ToolSpec(
            "camera_look_at_place",
            "Revisit a labeled place by its returned place_id. Turns to its saved source view, checks local "
            "background landmarks, and returns a fresh image. This aims at a view containing the object, not "
            "necessarily its center. Recheck the actual object, available space, framing, and light from the new "
            "image before advising where to stand. If landmarks disagree or are insufficient, the map is cleared "
            "and ok=false; explain and rescan if useful. A match means similar framing, not verified 3D location "
            "or safe access. Speak briefly before turning. Images cannot prove which spot sounds better: ask "
            "the person to move there with the intended microphone and run audio_check to compare.",
            {
                "type": "object",
                "properties": {"scan_id": identity, "place_id": {"type": "string"}},
                "required": ["scan_id", "place_id"],
            },
        ),
    ]
