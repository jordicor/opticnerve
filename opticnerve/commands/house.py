"""'house': what the inner mind of 'live --mind' knows about its home (map, diary, panorama), to read, scan or erase."""

from __future__ import annotations

import argparse
import shutil
from typing import Any, Dict, List, Optional

from ..config import Config
from ..errors import ConfigError
from ..launcher import cli_name
from ..mind.camera_model import model_named
from ..mind.house import DIARY_FILE, MAP_FILE, HouseDiary, HouseMap, house_dir
from ..mind.panorama import LABEL_MODEL, PANORAMA_DIR, SCAN_COVERAGES, Panorama
from ..proc import print_json
from .common import command

SHOW_DIARY_ENTRIES = 30


def house_text(
    zones: List[Dict[str, Any]],
    diary: List[Dict[str, Any]],
    places: List[Dict[str, Any]],
    references: Dict[str, Optional[str]],
    folder: Any,
) -> str:
    lines: List[str] = []
    if any(references.values()):
        made = ", ".join(f"{slug} {when[:16].replace('T', ' ') if when else 'not yet'}" for slug, when in references.items())
        lines.append(f"Panorama ({made}); places (name: pan, tilt; interest 0-3):")
        for place in places:
            lines.append(f"  {place['name']}: {place['pan']:+.2f}, {place['tilt']:+.2f}; interest {place['interest']}")
    if zones:
        lines.append("Map (pan, tilt: latest note; light; when):")
        for zone in zones:
            lines.append(f"  {zone['pan']:+.1f}, {zone['tilt']:+.1f}: {zone['note']} ({zone['light']}, {zone['seen']})")
            for kind in ("lit", "night_vision"):
                note = zone.get(f"{kind}_note")
                if note and note != zone["note"]:
                    lines.append(f"      {kind.replace('_', ' ')}: {note}")
    if diary:
        lines.append(f"Diary (latest {len(diary)}):")
        for entry in diary:
            lines.append(f"  {entry['at'][:16].replace('T', ' ')} [{entry.get('kind', 'note')}] {entry['text']}")
    if not lines:
        lines.append(
            f"Nothing yet: run '{cli_name()} live --mind chatgpt' (or --mind ollama) and let it look around, "
            f"or '{cli_name()} house scan' for a panorama."
        )
    lines.append(f"Files: {folder}")
    return "\n".join(lines)


def cmd_house_show(config: Config, args: argparse.Namespace) -> None:
    zones = HouseMap(config.camera_profile).known()
    diary = HouseDiary(config.camera_profile).recent(args.entries)
    panorama = Panorama(model_named(config.camera_model), config.camera_profile)
    if args.json:
        print_json(
            {
                "path": str(house_dir(config.camera_profile)),
                "map": zones,
                "diary": diary,
                "panorama": {
                    "references": panorama.references(),
                    "full_references": panorama.full_references(),
                    "places_named": panorama.captured(),
                    "places": panorama.places(),
                },
            }
        )
    else:
        print(house_text(zones, diary, panorama.places(), panorama.references(), house_dir(config.camera_profile)))


def cmd_house_clear(config: Config, args: argparse.Namespace) -> None:
    if not args.yes:
        raise ConfigError(
            f"house clear erases the house map, the diary and the panorama; confirm with: {cli_name()} house clear --yes"
        )
    removed = []
    for name in (MAP_FILE, DIARY_FILE):
        path = house_dir(config.camera_profile) / name
        if path.exists():
            path.unlink()
            removed.append(str(path))
    folder = house_dir(config.camera_profile) / PANORAMA_DIR
    if folder.exists():
        shutil.rmtree(folder)
        removed.append(str(folder))
    print_json({"removed": removed})


def cmd_house_scan(config: Config, args: argparse.Namespace) -> None:
    """Turn the head around the house, keep one full-resolution still per stop (people too: the stops they
    were in are rechecked by 'live --mind') as the reference of the light it sees in (day or night), and map
    its things."""
    import time
    from contextlib import ExitStack

    from ..body import Body, body_lease
    from ..mind.loop import frame_light
    from ..mind.panorama import (
        REFERENCES,
        SCAN_SPEED,
        StillCamera,
        capture_stop,
        map_scan,
        plan_labeler,
        scan_approaches,
        scan_light,
        scan_stops,
    )
    from ..pet.faces import yunet_detector
    from ..pet.pictures import fresh_picture

    config.require_camera()
    labeler = plan_labeler(args.model)
    detector = yunet_detector()
    panorama = Panorama(model_named(config.camera_model), config.camera_profile)
    started = time.monotonic()
    with ExitStack() as stack:
        stack.enter_context(body_lease(config))
        body = stack.enter_context(Body(config, video_source=args.video_source, fps=5.0, width=640, height=360))
        camera = stack.enter_context(StillCamera(config, body))
        home = body.position()
        if panorama.exists:
            image = fresh_picture(body)
            panorama.locate(image, home, frame_light(image)[0])
        stops = scan_stops(home[0], panorama.model(), coverage=args.coverage)
        ways = scan_approaches(stops, home[0])
        tiles = []
        try:
            for (pan, tilt), way in zip(stops, ways):
                body.look_at(pan, tilt, SCAN_SPEED)
                tiles.append(capture_stop(camera, pan, tilt, way, detector))
        finally:
            body.look_at(home[0], home[1], SCAN_SPEED)
    captured = round(time.monotonic() - started, 1)
    light = scan_light(tiles)
    if light not in REFERENCES:
        raise RuntimeError("Too dark to see anything (is the camera's night vision off?): nothing was kept.")
    results, places, refined = map_scan(tiles, labeler, panorama.model())
    moved = panorama.orientation["status"] == "misaligned"
    data = panorama.save_scan(results, places, refined, now=config.now(), coverage=args.coverage)
    if moved:
        HouseMap(config.camera_profile).clear()
    occupied = [result for result in results if result.people]
    if occupied:
        diary = HouseDiary(config.camera_profile)
        now = config.now()
        for result in occupied:
            who = "someone" if result.people == 1 else f"{result.people} people"
            diary.append(f"{who} in view during a house scan", now, pan=result.tile.pan, tilt=result.tile.tilt, kind="presence")
    reference = data["references"][light]
    print_json(
        {
            "panorama": str(house_dir(config.camera_profile) / PANORAMA_DIR),
            "light": REFERENCES[light],
            "stops": len(reference["stops"]),
            "coverage": args.coverage,
            "with_people": [
                {"pan": r["pan"], "tilt": r["tilt"], "people": r["people"]} for r in reference["stops"] if r["people"]
            ],
            "refined": refined,
            "places": [f"{place['name']} ({place['pan']:+.2f}, {place['tilt']:+.2f})" for place in data["places"]],
            "capture_seconds": captured,
            "total_seconds": round(time.monotonic() - started, 1),
        }
    )


def cmd_house_locate(config: Config, args: argparse.Namespace) -> None:
    """One local startup-style orientation check; no motion, audio, or provider calls."""
    from ..body import Body, body_lease
    from ..mind.loop import frame_light
    from ..pet.pictures import fresh_picture

    config.require_camera()
    panorama = Panorama(model_named(config.camera_model), config.camera_profile)
    if not panorama.exists:
        raise ConfigError("No room map yet; run house scan first")
    with body_lease(config, speaker=False), Body(config, muted=True) as body:
        image = fresh_picture(body)
        print_json(panorama.locate(image, body.position(), frame_light(image)[0]))


def register(sub: Any) -> None:
    house_p = sub.add_parser(
        "house",
        help="What the inner mind knows about its home: the map of what it saw at each head position, its diary and its panorama.",
        description="What the inner mind knows about its home: the map of what it saw at each head position, its diary and its panorama.",
    )
    actions = house_p.add_subparsers(dest="house_command", required=True, metavar="<action>")
    show_p = command(actions, "show", "Show the panorama places, the house map and the latest diary notes.", cmd_house_show)
    show_p.add_argument(
        "--entries", type=int, default=SHOW_DIARY_ENTRIES, help=f"Diary notes to show (default {SHOW_DIARY_ENTRIES})."
    )
    show_p.add_argument("--json", action="store_true", help="Print JSON.")
    command(
        actions,
        "locate",
        "Compare the current view with saved room landmarks locally; no motion or cloud call.",
        cmd_house_locate,
    )
    scan_p = command(
        actions,
        "scan",
        "Turn the head around the house (silently), keep one full-resolution frame per stop, map its things with the "
        "ChatGPT plan and stitch the panorama; people in view stay (the diary notes that someone was there, never who). "
        "Moves the camera.",
        cmd_house_scan,
    )
    scan_p.add_argument("--model", default=LABEL_MODEL, help=f"ChatGPT plan model that boxes the things (default {LABEL_MODEL}).")
    scan_p.add_argument("--video-source", default=None, help="Video source (default: the camera).")
    scan_p.add_argument(
        "--coverage",
        choices=SCAN_COVERAGES,
        default="quick",
        help="Quick: the usual two rows. Full: all available pan and tilt angles, including ceiling and floor.",
    )
    clear_p = command(actions, "clear", "Erase the house map, the diary and the panorama.", cmd_house_clear)
    clear_p.add_argument("--yes", action="store_true", help="Confirm erasing them.")
