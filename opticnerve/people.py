"""The people the pet may know: those who enrolled themselves ('people add'), in <bridge home>/people/.

people/<id>/person.json: {"version", "id", "name", "role" ("owner" or "member"), "places" (where a
member is at home; the owner is at home in every place), "learn" ("conversation": the pet may learn
about them from what they say; "explicit": it keeps only what they ask it to), "enrolled_at", "face":
{"model", "templates" (ArcFace embeddings of 512 numbers: a few per look they enrolled with, by day, in
the camera's night vision, with glasses...)}}. There is one owner. Nobody else is ever stored: a face that
matches nobody is compared on this computer and dropped (AGENTS.md rule 5).
The pet's memory of the person is people/<id>/memory.db (memory.py). 'people delete' removes the
person's folder, templates and memory included.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from . import paths
from .errors import ConfigError
from .files import exclusive_lock, write_atomic
from .launcher import cli_name

PEOPLE_DIR = "people"
PERSON_FILE = "person.json"
PERSON_VERSION = 1
ROLES = ("owner", "member")
LEARN = ("conversation", "explicit")
# Fact ids name their store (memory.py: pet-3, place-12, jordi-5): no person may take these.
RESERVED_IDS = ("pet", "place")
FACE_MODEL = "face-arcface"
EMBEDDING_SIZE = 512
# Templates of one person, every look together ('people add NAME --again' adds a look).
MAX_TEMPLATES = 40
# Changes to the people (enroll, a new look, learning, delete) take this lock, one at a time across processes.
LOCK_FILE = ".lock"
LOCK_SECONDS = 10.0
PERSON_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")


@dataclass(frozen=True)
class Person:
    id: str
    name: str
    role: str
    places: Tuple[str, ...]
    learn: str
    enrolled_at: str
    templates: Tuple[Tuple[float, ...], ...]
    recognize: bool = True
    remember: bool = True
    follow: bool = False

    def at_home(self, place: str) -> bool:
        return self.role == "owner" or place in self.places

    @property
    def role_text(self) -> str:
        return "the owner" if self.role == "owner" else "a member of " + ", ".join(self.places)

    def summary(self) -> Dict[str, Any]:
        """What 'people list' shows: never the templates."""
        return {
            "id": self.id,
            "name": self.name,
            "role": self.role,
            "places": list(self.places) if self.role == "member" else "all",
            "learn": self.learn,
            "enrolled_at": self.enrolled_at,
            "face_samples": len(self.templates),
        }


def people_dir() -> Path:
    return paths.home() / PEOPLE_DIR


@contextmanager
def changing() -> Iterator[None]:
    """One change to the people at a time, across processes: a look added while someone is deleted must not
    bring them back."""
    folder = people_dir()
    folder.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(
        folder / LOCK_FILE, LOCK_SECONDS, lambda: RuntimeError("Another command is changing the enrolled people; try again")
    ):
        yield


def person_id(name: str) -> str:
    """A file-safe id from a name: "José María" -> "jose-maria"."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_name.lower()).strip("-")[:40].strip("-")
    if not PERSON_ID.match(slug):
        raise ConfigError(f"The name {name!r} needs some letters or digits")
    if slug in RESERVED_IDS:
        raise ConfigError(f"The name {name!r} is taken by the pet's own memory; enroll with another name")
    return slug


def valid_template(item: Any) -> bool:
    return (
        isinstance(item, (list, tuple))
        and len(item) == EMBEDDING_SIZE
        and all(isinstance(value, (int, float)) and math.isfinite(value) for value in item)
        and any(value != 0 for value in item)
    )


def _invalid(path: Path, why: str) -> ConfigError:
    return ConfigError(f"Invalid {path}: {why}. Delete that person with: {cli_name()} people delete NAME --yes")


def _load(path: Path) -> Person:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise _invalid(path, str(exc)) from exc
    if not isinstance(data, dict) or data.get("version") != PERSON_VERSION:
        raise _invalid(path, f"not a person file of version {PERSON_VERSION}")
    face = data.get("face")
    if not isinstance(face, dict) or face.get("model") != FACE_MODEL:
        model = face.get("model") if isinstance(face, dict) else None
        raise _invalid(path, f"its face templates are of the model {model!r}, not {FACE_MODEL}: enroll them again")
    templates = face.get("templates")
    if (
        not isinstance(templates, list)
        or len(templates) > MAX_TEMPLATES
        or (not templates and data.get("role") != "owner")
        or not all(valid_template(item) for item in templates)
    ):
        raise _invalid(
            path, f"the face templates must be 1 to {MAX_TEMPLATES} lists of {EMBEDDING_SIZE} finite numbers, not all zero"
        )
    role, places = data.get("role"), data.get("places")
    if role not in ROLES or not isinstance(places, list) or not all(isinstance(place, str) for place in places):
        raise _invalid(path, "role must be owner or member, and places a list of place names")
    if data.get("id") != path.parent.name or not isinstance(data.get("name"), str):
        raise _invalid(path, "its id must be its folder name, and it needs a name")
    if data.get("learn") not in LEARN:
        raise _invalid(path, f"learn must be one of {', '.join(LEARN)}")
    switches = data.get("switches", {})
    if not isinstance(switches, dict) or not all(
        key in {"recognize", "remember", "follow"} and isinstance(value, bool) for key, value in switches.items()
    ):
        raise _invalid(path, "recognize, remember and follow must be switches (true or false)")
    return Person(
        id=data["id"],
        name=data["name"],
        role=role,
        places=tuple(places),
        learn=data["learn"],
        enrolled_at=str(data.get("enrolled_at", "")),
        templates=tuple(tuple(float(value) for value in item) for item in templates),
        recognize=switches.get("recognize", bool(templates)),
        remember=switches.get("remember", True),
        follow=switches.get("follow", False),
    )


def load_people() -> List[Person]:
    folder = people_dir()
    if not folder.is_dir():
        return []
    return [_load(path) for path in sorted(folder.glob(f"*/{PERSON_FILE}"))]


def people_at(place: str) -> List[Person]:
    """The people the pet may recognize at ``place``: the owner and that place's members."""
    return [person for person in load_people() if person.at_home(place) and person.recognize and person.templates]


def find_person(name: str) -> Person:
    wanted = person_id(name)
    person = person_by_id(wanted)
    if person is not None:
        return person
    raise ConfigError(f"Nobody called {name!r} is enrolled; see: {cli_name()} people list")


def person_by_id(pid: str) -> Optional[Person]:
    if not isinstance(pid, str) or not PERSON_ID.fullmatch(pid):
        return None
    path = people_dir() / pid / PERSON_FILE
    return _load(path) if path.is_file() else None


def default_learn(role: str) -> str:
    """The owner lets the pet learn from conversations; a member keeps only what they ask, unless they choose."""
    return "conversation" if role == "owner" else "explicit"


def save_person(
    name: str,
    role: str,
    places: Sequence[str],
    templates: Sequence[Sequence[float]],
    enrolled_at: datetime,
    learn: Optional[str] = None,
) -> Person:
    """Store a new person; refuses a second owner or a name already enrolled."""
    if role not in ROLES:
        raise ConfigError(f"role must be one of {', '.join(ROLES)}; got {role!r}")
    learn = default_learn(role) if learn is None else learn
    if learn not in LEARN:
        raise ConfigError(f"learn must be one of {', '.join(LEARN)}; got {learn!r}")
    if role == "member" and not places:
        raise ConfigError("A member needs the places where they are at home")
    templates = [[float(value) for value in item] for item in templates]
    if not 0 < len(templates) <= MAX_TEMPLATES or not all(valid_template(item) for item in templates):
        raise ConfigError(f"Face templates must be 1 to {MAX_TEMPLATES} lists of {EMBEDDING_SIZE} finite numbers, not all zero")
    with changing():
        return _save_new(name, role, places, templates, enrolled_at, learn)


def _save_new(
    name: str, role: str, places: Sequence[str], templates: List[List[float]], enrolled_at: datetime, learn: str
) -> Person:
    pid = person_id(name)
    people = load_people()
    if any(person.id == pid for person in people):
        raise ConfigError(f"{name!r} is already enrolled; to enroll again: {cli_name()} people delete {pid} --yes")
    if role == "owner" and any(person.role == "owner" for person in people):
        raise ConfigError("There is already an owner; enroll this person as a member (--role member)")
    data = {
        "version": PERSON_VERSION,
        "id": pid,
        "name": name.strip(),
        "role": role,
        "places": [] if role == "owner" else sorted(set(places)),
        "learn": learn,
        "enrolled_at": enrolled_at.isoformat(timespec="seconds"),
        "face": {"model": FACE_MODEL, "templates": [[round(float(value), 6) for value in item] for item in templates]},
    }
    path = people_dir() / pid / PERSON_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, (json.dumps(data, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
    return _load(path)


def panel_owner(name: str, now: datetime) -> Person:
    """Select the named owner or create the first owner without enrolling a face."""
    with changing():
        pid = person_id(name)
        for person in load_people():
            if person.id == pid and person.role == "owner":
                return person
        return _save_new(name, "owner", [], [], now, default_learn("owner"))


def set_switches(name: str, switches: dict) -> Person:
    if (
        not isinstance(switches, dict)
        or not switches
        or not all(key in {"recognize", "remember", "follow"} and isinstance(value, bool) for key, value in switches.items())
    ):
        raise ConfigError("Give one or more boolean switches: recognize, remember or follow.")
    with changing():
        person = find_person(name)
        path = people_dir() / person.id / PERSON_FILE
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("switches", {}).update(switches)
        write_atomic(path, (json.dumps(data, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
        return _load(path)


def room_for_templates(person: Person) -> int:
    return MAX_TEMPLATES - len(person.templates)


def add_templates(name: str, templates: Sequence[Sequence[float]]) -> Person:
    """Another look of someone enrolled (night vision, glasses): its templates join theirs."""
    added = [[float(value) for value in item] for item in templates]
    if not added or not all(valid_template(item) for item in added):
        raise ConfigError(f"Face templates must be lists of {EMBEDDING_SIZE} finite numbers, not all zero")
    with changing():
        person = find_person(name)
        if len(added) > room_for_templates(person):
            raise ConfigError(
                f"{person.name} has {len(person.templates)} face templates: room for {room_for_templates(person)} more "
                f"of {MAX_TEMPLATES}"
            )
        path = people_dir() / person.id / PERSON_FILE
        data = json.loads(path.read_text(encoding="utf-8"))
        data["face"]["templates"].extend([round(value, 6) for value in item] for item in added)
        write_atomic(path, (json.dumps(data, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
        return _load(path)


def set_learn(name: str, learn: str) -> Person:
    """Switch whether the pet may learn about this person from what they say."""
    if learn not in LEARN:
        raise ConfigError(f"learn must be one of {', '.join(LEARN)}; got {learn!r}")
    with changing():
        person = find_person(name)
        path = people_dir() / person.id / PERSON_FILE
        data = json.loads(path.read_text(encoding="utf-8"))
        data["learn"] = learn
        write_atomic(path, (json.dumps(data, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
        return _load(path)


def delete_person(name: str) -> Path:
    """Remove a person's folder (templates and everything kept about them), even when a file in it, or
    another person's, is damaged."""
    folder = people_dir() / person_id(name)
    with changing():
        if not folder.is_dir():
            raise ConfigError(f"Nobody called {name!r} is enrolled; see: {cli_name()} people list")
        from .panel.devices import revoke_person

        revoke_person(folder.name)
        shutil.rmtree(folder)
    return folder
