"""'memory': what the pet knows about its people, the place of this camera and itself, for the owner."""

from __future__ import annotations

import argparse
from typing import Any, Dict, List

from .. import memory
from ..config import Config
from ..errors import ConfigError
from ..launcher import cli_name
from ..memory import MAX_FACT_CHARS, PET, PLACE, Audience
from ..mind.brain import MIND_BRAINS, REASONING_EFFORTS
from ..people import load_people, person_id
from ..proc import print_json
from .common import command


def _view(config: Config) -> List[Dict[str, Any]]:
    """Every store the owner may read from this camera: the pet, its place and each enrolled person."""
    stores = [(PET, "the pet itself"), (PLACE, f"this place ({config.place})")]
    stores += [(person.id, f"{person.name} ({person.role_text})") for person in load_people()]
    view = []
    for scope, title in stores:
        facts, total = memory.active_facts(scope, config.place, everywhere=True)
        view.append(
            {
                "scope": scope,
                "title": title,
                "count": total,
                "archived": memory.archived_count(scope, config.place),
                "facts": [fact.as_dict() for fact in facts],
            }
        )
    return view


def cmd_memory_show(config: Config, args: argparse.Namespace) -> None:
    view = _view(config)
    stats = memory.stats()
    if args.json:
        print_json({"stats": stats, "stores": view})
        return
    if stats["first_seen"]:
        print(
            f"Around since {stats['first_seen'][:10]}: {stats['conversations']} conversations, "
            f"{stats['games_played']} games; last seen {stats['last_seen'][:16]} (UTC)."
        )
    for store in view:
        print(
            f"About {store['title']}: {store['count']} facts" + (f" ({store['archived']} archived)" if store["archived"] else "")
        )
        for fact in store["facts"]:
            how = "kept on purpose" if fact["explicit"] else "learned"
            print(f"  [{fact['id']}] {fact['said_at'][:10]} ({how}) {fact['text']}")
    print(f"Other places: --camera NAME. Search: {cli_name()} memory search WORDS.")


def _scope(config: Config, about: str) -> str:
    if about in (PET, PLACE):
        return about
    scope = person_id(about)
    if scope not in {person.id for person in load_people()}:
        raise ConfigError(f"Nobody called {about!r} is enrolled; see: {cli_name()} people list")
    return scope


def cmd_memory_add(config: Config, args: argparse.Namespace) -> None:
    # The owner speaks here: a fact for anyone, kept on purpose.
    fact = memory.add_fact(
        _scope(config, args.about),
        config.place,
        " ".join(args.text),
        explicit=True,
        source=Audience.owner(config).source(),
        camera=config.camera_profile,
    )
    print_json({"remembered": fact.as_dict()})


def cmd_memory_search(config: Config, args: argparse.Namespace) -> None:
    scopes = [PET, PLACE] + [person.id for person in load_people()]
    facts = memory.search_facts(scopes, config.place, " ".join(args.words), touch=False, everywhere=True)
    print_json({"facts": [fact.as_dict() for fact in facts]})


def cmd_memory_forget(config: Config, args: argparse.Namespace) -> None:
    print_json(memory.forget(Audience.owner(config), args.fact_id))


def cmd_memory_sleep(config: Config, args: argparse.Namespace) -> None:
    """A night of the memory of this camera's place, now: with --mind its brain merges and archives what the
    pet learned there; without, only the archive cap."""
    brain = None
    if args.mind is not None:
        if not config.learn_from_talk:
            raise ConfigError(
                'Learning is switched off at this camera (OPTICNERVE_LEARN_FROM_TALK or its "learn_from_talk"): '
                "what it learned is not sent to a brain; run memory sleep without --mind for the archive cap"
            )
        from ..mind.brain import create_mind_brain

        brain = create_mind_brain(config, args.mind, args.mind_model, args.mind_effort, args.mind_url)
    from ..realtime.tools import LANGUAGE_NAMES

    print_json(
        {"place": config.place, "stores": memory.sleep(config.place, brain, LANGUAGE_NAMES.get(config.language, config.language))}
    )


def cmd_memory_clear(config: Config, args: argparse.Namespace) -> None:
    if not args.yes:
        raise ConfigError(
            f"memory clear erases every fact the pet keeps and its stats; confirm with: {cli_name()} memory clear --yes"
        )
    print_json({"cleared": memory.clear_facts()})


def register(sub: Any) -> None:
    memory_p = sub.add_parser(
        "memory",
        help="What the pet knows about its people, this place and itself (text only, on this computer).",
        description=(
            "What the pet knows about each enrolled person (people/<id>/memory.db), each place (places/<place>/memory.db) "
            "and itself (pet/memory.db): facts someone asked it to keep and facts it learned in conversations, each with "
            "where it came from. The place is the one of --camera."
        ),
    )
    actions = memory_p.add_subparsers(dest="memory_command", required=True, metavar="<action>")

    show_p = command(actions, "show", "Show every fact of the pet, this place and each person, with ids.", cmd_memory_show)
    show_p.add_argument("--json", action="store_true", help="Print JSON with where each fact came from.")

    add_p = command(actions, "add", f"Keep one short fact (at most {MAX_FACT_CHARS} characters).", cmd_memory_add)
    add_p.add_argument("--about", required=True, help="pet, place (this camera's) or the name of an enrolled person.")
    add_p.add_argument("text", nargs="+", help="The fact, for example: likes green tea.")

    search_p = command(actions, "search", "Find facts by a few words, as recall does in a conversation.", cmd_memory_search)
    search_p.add_argument("words", nargs="+", help="Words to look for.")

    forget_p = command(
        actions, "forget", "Forget one fact by its id, with the lines it came from (see memory show).", cmd_memory_forget
    )
    forget_p.add_argument("fact_id", help="Fact id, for example jordi-5, place-3 or pet-2.")

    sleep_p = command(
        actions,
        "sleep",
        "Tidy the memory of this place now, as 'live' does every night in its quiet hours (sends facts to the brain).",
        cmd_memory_sleep,
    )
    sleep_p.add_argument(
        "--mind", choices=MIND_BRAINS, default=None, help="The brain that merges and archives (none: only the archive cap)."
    )
    sleep_p.add_argument("--mind-model", default=None, help="Its model.")
    sleep_p.add_argument("--mind-effort", choices=REASONING_EFFORTS, default=None, help="Its reasoning effort.")
    sleep_p.add_argument("--mind-url", default=None, help="Its URL (ollama, openai).")

    clear_p = command(actions, "clear", "Erase every fact and the stats (the conversations stay: talk clear).", cmd_memory_clear)
    clear_p.add_argument("--yes", action="store_true", help="Confirm erasing everything.")
