"""'people': the people the pet may recognize, who enroll themselves by looking at a camera."""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import Counter
from typing import Any, Callable, List, Optional, Tuple

from ..config import Config, camera_places
from ..errors import ConfigError
from ..launcher import cli_name
from ..memory import drop_person
from ..people import (
    LEARN,
    MAX_TEMPLATES,
    ROLES,
    add_templates,
    delete_person,
    find_person,
    load_people,
    people_dir,
    person_id,
    room_for_templates,
    save_person,
    set_learn,
)
from ..pet.faces import FRONTAL_YAW_RATIO, MATCH_CLEAR, face_quality, sure_face, yaw_ratio
from ..proc import print_json
from .common import command

ENROLL_SAMPLES = 5
ENROLL_SECONDS = 60.0
ENROLL_FPS = 4.0
ENROLL_SIZE = (1280, 720)
# A sample needs one face at least this wide (pixels of the 1280x720 picture), facing the camera.
ENROLL_MIN_FACE_PIXELS = 80
ENROLL_SPACING_SECONDS = 0.7
# Twice the samples are taken and the sharpest kept (the variance of the aligned face's Laplacian: a blurred
# face is a poor template); a face nearly black or burned white is not taken at all (its mean gray, 0-1).
ENROLL_CANDIDATES_PER_SAMPLE = 2
ENROLL_BRIGHTNESS = (0.12, 0.92)
FRAME_TIMEOUT_SECONDS = 10.0

Frame = Tuple[float, Any]
# A face of a frame -> (its embedding, sharpness, brightness).
Sample = Callable[[Any, Any], Tuple[Any, float, float]]


def face_sample(embedder: Any) -> Sample:
    """What enrollment measures of one face, with a pet.faces.FaceEmbedder."""

    def sample(image: Any, row: Any) -> Tuple[Any, float, float]:
        aligned = embedder.aligned(image, row)
        sharpness, brightness = face_quality(aligned)
        return embedder.embed(aligned), sharpness, brightness

    return sample


def collect_face_samples(
    next_frame: Callable[[], Frame],
    detector: Any,
    sample: Sample,
    *,
    samples: int,
    seconds: float,
    belongs: Optional[Callable[[Any], bool]] = None,
    clock: Callable[[], float] = time.monotonic,
    say: Callable[[str], None] = lambda text: print(text, file=sys.stderr, flush=True),
) -> List[Any]:
    """Embeddings of the one face that looks at the camera: up to ENROLL_CANDIDATES_PER_SAMPLE x ``samples``
    candidates at least ENROLL_SPACING_SECONDS apart, of which the ``samples`` sharpest are kept. A candidate
    that does not look like every one before (another person stepped in) is not taken, nor, with ``belongs``
    (someone enrolled adds a look), one the pet would not clearly take for that person. ``next_frame`` blocks
    until a new frame. After ``seconds`` it keeps the sharpest of what it has if that is enough, else it fails."""
    taken: List[Tuple[float, Any]] = []
    wanted = samples * ENROLL_CANDIDATES_PER_SAMPLE
    last_ts, last_taken = None, -1e9
    deadline = clock() + seconds
    missed: Counter = Counter()
    while len(taken) < wanted:
        if clock() >= deadline:
            if len(taken) >= samples:
                break
            raise RuntimeError(
                f"Only {len(taken)} of {samples} face samples in {seconds:g}s"
                + (" (frames with " + ", ".join(f"{why}: {count}" for why, count in missed.most_common()) + ")" if missed else "")
                + ". "
                "Face the camera alone, a meter or two away, in good light, and try again."
            )
        ts, frame = next_frame()
        if ts == last_ts or ts - last_taken < ENROLL_SPACING_SECONDS:
            continue
        last_ts = ts
        image = detector.bgr(frame)
        rows = detector.rows(image)
        # Only sure detections are faces here: a still object a detector half-believes is not a second person.
        rows = [] if rows is None else [row for row in rows if sure_face(row)]
        if len(rows) != 1:
            missed["no face" if not rows else "more than one face"] += 1
            continue
        row = rows[0]
        if float(row[2]) < ENROLL_MIN_FACE_PIXELS:
            missed["a face too small (come closer)"] += 1
            continue
        if abs(yaw_ratio(row[4:14])) > FRONTAL_YAW_RATIO:
            missed["a face turned away"] += 1
            continue
        feature, sharpness, brightness = sample(image, row)
        if not ENROLL_BRIGHTNESS[0] <= brightness <= ENROLL_BRIGHTNESS[1]:
            missed["a face too dark or too bright"] += 1
            continue
        if any(float(feature @ earlier) < MATCH_CLEAR for _, earlier in taken):
            missed["a face unlike the first samples"] += 1
            continue
        if belongs is not None and not belongs(feature):
            missed["a face not clearly the person enrolled"] += 1
            continue
        taken.append((sharpness, feature))
        last_taken = ts
        say(f"face sample {len(taken)} of {wanted}; turn your head a little for the next one")
    taken.sort(key=lambda item: item[0], reverse=True)
    return [feature for _, feature in taken[:samples]]


def _clearly(identifier: Any, person: str) -> Callable[[Any], bool]:
    """Whether a face is clearly ``person`` among everyone enrolled: with the margin over the next one."""
    return lambda feature: identifier.match(feature).person == person


def cmd_people_add(config: Config, args: argparse.Namespace) -> None:
    from ..body import FrameStream
    from ..models import model_path
    from ..pet.faces import FaceDetector, FaceEmbedder, FaceIdentifier

    if args.samples < 1:
        raise ConfigError("--samples must be at least 1")
    if not (math.isfinite(args.seconds) and args.seconds > 0):
        raise ConfigError("--seconds must be a positive number")
    enrolled: Optional[Any] = None
    if args.again:
        if args.role is not None or args.place or args.learn is not None:
            raise ConfigError("--again adds a look to someone enrolled: their role, places and learning stay as they are")
        enrolled = find_person(args.name)
        if args.samples > room_for_templates(enrolled):
            raise ConfigError(
                f"{enrolled.name} has {len(enrolled.templates)} face templates: room for {room_for_templates(enrolled)} "
                f"more of {MAX_TEMPLATES} (--samples)"
            )
    else:
        role = args.role or "member"
        if role == "owner" and args.place:
            raise ConfigError("The owner is at home in every place: drop --place")
        places = [] if role == "owner" else (args.place or [config.place])
        unknown = sorted(set(places) - set(camera_places()))
        if unknown:
            raise ConfigError(f"No camera is in {', '.join(unknown)}; the places here: {', '.join(camera_places())}")
        if args.name.strip().lower() in {person.name.lower() for person in load_people()}:
            raise ConfigError(
                f"{args.name!r} is already enrolled; to add another look (night vision, glasses): "
                f"{cli_name()} people add {args.name!r} --again"
            )
    detector = FaceDetector(model_path("face-yunet"))
    embedder = FaceEmbedder(model_path("face-arcface"))
    width, height = ENROLL_SIZE
    print(
        f"{'Adding a look of' if enrolled else 'Enrolling'} {args.name}: only with their consent. They look at the camera "
        f"alone, a meter or two away; {args.samples} samples, up to {args.seconds:g}s.",
        file=sys.stderr,
        flush=True,
    )
    # The camera itself, never a file: the person enrolls by being there.
    with FrameStream(config, "camera", ENROLL_FPS, width, height, camera_stream=config.rtsp_stream) as stream:
        seen = {"counter": 0}

        def next_frame() -> Frame:
            seen["counter"], ts, frame = stream.wait_for_new(seen["counter"], FRAME_TIMEOUT_SECONDS)
            return ts, frame

        templates = collect_face_samples(
            next_frame,
            detector,
            face_sample(embedder),
            samples=args.samples,
            seconds=args.seconds,
            belongs=None if enrolled is None else _clearly(FaceIdentifier(embedder, load_people()), enrolled.id),
        )
    if enrolled is not None:
        person = add_templates(enrolled.id, templates)
        print_json({"added_look": person.summary(), "file": str(people_dir() / person.id)})
        return
    person = save_person(args.name, role, places, templates, config.now(), learn=args.learn)
    print_json({"enrolled": person.summary(), "file": str(people_dir() / person.id)})


def cmd_people_list(args: argparse.Namespace) -> None:
    people = [person.summary() for person in load_people()]
    if args.json:
        print_json({"path": str(people_dir()), "people": people})
        return
    if not people:
        print(f"Nobody enrolled: the pet recognizes nobody. Enroll with: {cli_name()} people add NAME")
    for person in people:
        places = "every place" if person["places"] == "all" else ", ".join(person["places"])
        print(
            f"{person['name']}  {person['role']} ({places})  learns from {person['learn']}  "
            f"{person['face_samples']} face samples  since {person['enrolled_at']}"
        )
    print(f"Files: {people_dir()}")


def cmd_people_set(args: argparse.Namespace) -> None:
    print_json({"person": set_learn(args.name, args.learn).summary()})


def cmd_people_delete(args: argparse.Namespace) -> None:
    if not args.yes:
        raise ConfigError(
            f"people delete erases {args.name!r}, their face templates and what the pet knows about them; confirm with --yes"
        )
    if not (people_dir() / person_id(args.name)).is_dir():
        raise ConfigError(f"Nobody called {args.name!r} is enrolled; see: {cli_name()} people list")
    # First what they said to the pet goes and nothing kept elsewhere points at them: if this stops halfway, the
    # same command finishes it.
    drop_person(person_id(args.name))
    print_json({"deleted": args.name, "folder": str(delete_person(args.name))})


def register(sub: Any) -> None:
    people_p = sub.add_parser(
        "people",
        help="The people the pet may recognize: they enroll themselves by looking at the camera.",
        description=(
            "The people the pet may recognize (people/ in the bridge home): the owner, at home in every place, and "
            "members of places such as family. Each enrolls with their consent by looking at a camera; their face "
            "templates stay on this computer and 'people delete' erases them. Anyone else is a guest whose face is "
            "compared on this computer and dropped."
        ),
    )
    actions = people_p.add_subparsers(dest="people_command", required=True, metavar="<action>")
    add_p = command(actions, "add", "Enroll someone who looks at the camera now (with their consent).", cmd_people_add)
    add_p.add_argument("name", help="Their name, as the pet will call them.")
    add_p.add_argument("--role", choices=ROLES, default=None, help="owner (one, every place) or member (default).")
    add_p.add_argument(
        "--again",
        action="store_true",
        help="Add another look of someone already enrolled (the camera's night vision, glasses, a beard): they are "
        "recognized in it too. Their new samples must look like them.",
    )
    add_p.add_argument(
        "--place", action="append", default=None, help="A place where a member is at home (repeatable; default: this camera's)."
    )
    add_p.add_argument("--samples", type=int, default=ENROLL_SAMPLES, help=f"Face samples to take (default {ENROLL_SAMPLES}).")
    add_p.add_argument(
        "--seconds", type=float, default=ENROLL_SECONDS, help=f"Give up after this long (default {ENROLL_SECONDS:g})."
    )
    add_p.add_argument(
        "--learn",
        choices=LEARN,
        default=None,
        help="conversation: the pet may learn about them from what they say; explicit: it keeps only what they ask "
        "(default: conversation for the owner, explicit for a member).",
    )
    list_p = command(actions, "list", "List the enrolled people (never their templates).", cmd_people_list, needs_config=False)
    list_p.add_argument("--json", action="store_true", help="Print JSON.")
    set_p = command(
        actions, "set", "Change whether the pet may learn about someone from what they say.", cmd_people_set, needs_config=False
    )
    set_p.add_argument("name", help="Their name or id from 'people list'.")
    set_p.add_argument("--learn", choices=LEARN, required=True, help="conversation or explicit (only what they ask to keep).")
    delete_p = command(
        actions, "delete", "Erase someone, their face templates and their memory.", cmd_people_delete, needs_config=False
    )
    delete_p.add_argument("name", help="Their name or id from 'people list'.")
    delete_p.add_argument("--yes", action="store_true", help="Confirm erasing them.")
