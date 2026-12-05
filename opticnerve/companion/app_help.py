"""A product's guide for its own AI: how the app works and what the AI can do, found by a few English words.

Articles are Markdown files with a small header (id, title, keywords, related, last_reviewed) and a
``## Short answer`` section. They are written in English; the AI answers in the conversation's language.
"""

from __future__ import annotations

import datetime
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ..errors import ConfigError
from ..realtime import ToolSpec
from ..tool_args import string_arg

FIELDS = ("id", "title", "keywords", "related", "last_reviewed")
OVERVIEW = "overview"
SHORT_ANSWER = "## Short answer"
# The best two articles come whole, a third as its short answer: enough to answer, short enough to say.
FULL_ARTICLES = 2
MAX_ARTICLES = 3
# An article far below the best match is noise, not a second answer.
RELATIVE_CUTOFF = 0.2
MAX_QUERY_CHARS = 300
ARTICLE_ID = re.compile(r"[a-z][a-z0-9_]*")
WORD = re.compile(r"[a-z0-9]+")
STOP_WORDS = frozenset(
    "a an and are as at be but by can could do does for from had has have how i if in is it its me my of on "
    "or so that the their them then there these they this to was we what when where which who why will with "
    "would you your".split()
)
ENGLISH = "English"
GROUNDING = (
    "Say only what these articles support. If they do not cover the question, say you could not find "
    "it documented instead of guessing, and never invent menus, buttons, settings or abilities; a missing "
    "article does not prove a feature is absent. When you can do what they ask yourself, offer to do it."
)
NOTHING_FOUND = (
    "No article matches. Try other English words, or open overview. If nothing fits, say you could not find "
    "documented information about it."
)


def guidance(languages: tuple[str, ...]) -> str:
    """How to use the articles, with the languages of the app's screens (the product's app_languages)."""
    if languages == (ENGLISH,):
        screens = "The app's screens are in English: say button and setting names as written here."
    else:
        screens = (
            f"The app's screens follow the phone's language ({', '.join(languages[:-1])} or {languages[-1]}, else "
            "English): say button and setting names as the app shows them, in the conversation's language when it "
            "is one of those, otherwise as written here, and add the English name when it helps."
        )
    return (
        "This is the app's own guide, written in English; in it, 'the AI' means you. Answer in the language of this "
        "conversation, not in English because the guide is, in a few spoken sentences: do not read Markdown, "
        f"article ids or tool names aloud. {screens} {GROUNDING}"
    )


def stem(word: str) -> str:
    """Folds the common English endings, so tracking finds track and views finds view."""
    for suffix, keep in (("ing", 4), ("ed", 4), ("s", 3)):
        if word.endswith(suffix) and len(word) - len(suffix) >= keep:
            return word[: -len(suffix)]
    return word


def terms(text: str) -> list[str]:
    return [stem(word) for word in WORD.findall(text.lower()) if len(word) > 1 and word not in STOP_WORDS]


def phrase(text: str) -> str:
    """Lowercase words separated by single spaces and padded, to find a keyword phrase inside a query."""
    return f" {' '.join(WORD.findall(text.lower()))} "


@dataclass(frozen=True)
class HelpArticle:
    id: str
    title: str
    keywords: tuple[str, ...]
    related: tuple[str, ...]
    reviewed: datetime.date
    body: str
    short_answer: str

    @classmethod
    def parse(cls, path: Path) -> HelpArticle:
        # Git may check text out with CRLF on Windows; the articles' content does not depend on it.
        text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        lines = text.split("\n")
        if lines[0] != "---" or "---" not in lines[1:]:
            raise ConfigError(f"Help article {path} must start with a --- header block closed by ---")
        end = lines.index("---", 1)
        header: dict[str, str] = {}
        for line in lines[1:end]:
            key, separator, value = line.partition(":")
            if not separator or key.strip() in header:
                raise ConfigError(f"Help article {path}: header lines are unique 'key: value' pairs; got {line!r}")
            header[key.strip()] = value.strip()
        if tuple(sorted(header)) != tuple(sorted(FIELDS)) or not all(header.values()):
            raise ConfigError(f"Help article {path} needs exactly these non-empty header fields: {', '.join(FIELDS)}")
        if header["id"] != path.stem or not ARTICLE_ID.fullmatch(header["id"]):
            raise ConfigError(f"Help article {path}: id must be the file name, lowercase with underscores")
        try:
            reviewed = datetime.date.fromisoformat(header["last_reviewed"])
        except ValueError as error:
            raise ConfigError(f"Help article {path}: last_reviewed must be a YYYY-MM-DD date") from error
        body = "\n".join(lines[end + 1 :]).strip()
        sections = re.split(r"^(?=## )", body, flags=re.MULTILINE)
        short = [section for section in sections if section.startswith(SHORT_ANSWER + "\n")]
        if len(short) != 1:
            raise ConfigError(f"Help article {path} needs exactly one '{SHORT_ANSWER}' section")
        short_answer = " ".join(short[0][len(SHORT_ANSWER) :].split())
        keywords = tuple(word.strip() for word in header["keywords"].split(","))
        related = tuple(word.strip() for word in header["related"].split(","))
        if not short_answer or not all(keywords) or not all(related):
            raise ConfigError(f"Help article {path}: empty short answer, keyword or related id")
        return cls(header["id"], header["title"], keywords, related, reviewed, body, short_answer)


class HelpLibrary:
    def __init__(self, articles: list[HelpArticle], languages: tuple[str, ...] = (ENGLISH,)):
        if not articles:
            raise ConfigError("A help library needs at least one article")
        # The product profile checked them (ProductProfile.load).
        self.guidance = guidance(languages)
        self.articles = {article.id: article for article in articles}
        if len(self.articles) != len(articles):
            raise ConfigError("Help article ids must be unique")
        if OVERVIEW not in self.articles:
            # The tool and an empty answer send the model there.
            raise ConfigError(f"A help library needs an article with id {OVERVIEW}: what the AI can do, by topic")
        for article in articles:
            unknown = [name for name in article.related if name not in self.articles or name == article.id]
            if unknown:
                raise ConfigError(f"Help article {article.id} relates to unknown or itself: {', '.join(unknown)}")
        self._keywords = {}
        self._titles = {}
        self._bodies = {}
        self._phrases = {}
        frequency: Counter[str] = Counter()
        for article in articles:
            self._keywords[article.id] = set(terms(" ".join(article.keywords))) | set(terms(article.id.replace("_", " ")))
            self._titles[article.id] = set(terms(article.title))
            self._bodies[article.id] = Counter(terms(article.body))
            self._phrases[article.id] = [phrase(keyword) for keyword in article.keywords if " " in keyword.strip()]
            frequency.update(self._keywords[article.id] | self._titles[article.id] | set(self._bodies[article.id]))
        count = len(articles)
        self._weight = {term: math.log((count + 1) / (seen + 0.5)) for term, seen in frequency.items()}

    @classmethod
    def load(cls, folder: Path, languages: tuple[str, ...] = (ENGLISH,)) -> HelpLibrary:
        if not folder.is_dir():
            raise ConfigError(f"The product's help folder is missing: {folder}")
        return cls([HelpArticle.parse(path) for path in sorted(folder.glob("*.md"))], languages)

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            "app_help",
            "Look up this app's own guide: how to connect, its screens and where each setting is, and everything you "
            "can do for the user, with examples. Use it before answering a question about the app or your own "
            "abilities, and when they wonder what they could try. The guide is in English: write query in English, "
            "whatever the conversation language, and answer in the conversation language. Give article instead to "
            "open one by its id (overview lists everything you can do).",
            {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "A few English words about what they want to know, such as 'hide the preview' "
                        "or 'how noisy is it here'.",
                    },
                    "article": {
                        "type": "string",
                        "enum": sorted(self.articles),
                        "description": "An article id from an earlier result, or overview.",
                    },
                },
            },
        )

    def search(self, query: str) -> list[HelpArticle]:
        wanted = set(terms(query))
        padded = phrase(query)
        scores = {}
        for name in self.articles:
            score = sum(
                self._weight.get(term, 0.0)
                * (
                    3.0 * (term in self._keywords[name])
                    + 2.0 * (term in self._titles[name])
                    + 0.5 * min(self._bodies[name][term], 4)
                )
                for term in wanted
            )
            score += 3.0 * sum(keyword in padded for keyword in self._phrases[name])
            if score > 0:
                scores[name] = score
        if not scores:
            return []
        best = max(scores.values())
        ranked = sorted(
            (name for name, score in scores.items() if score >= best * RELATIVE_CUTOFF), key=lambda name: (-scores[name], name)
        )
        return [self.articles[name] for name in ranked[:MAX_ARTICLES]]

    def lookup(self, args: dict) -> dict:
        if set(args) - {"query", "article"}:
            raise ConfigError("app_help takes either query or article")
        # Models often send null for the parameter they leave out.
        args = {key: value for key, value in args.items() if value is not None}
        if len(args) != 1:
            raise ConfigError("app_help takes either query or article, not both")
        if "article" in args:
            name = string_arg(args, "article")
            if name not in self.articles:
                raise ConfigError(f"Unknown help article {name!r}; the ids are: {', '.join(sorted(self.articles))}")
            found = [self.articles[name]]
        else:
            query = string_arg(args, "query").strip()
            if not query or len(query) > MAX_QUERY_CHARS:
                raise ConfigError(f"The help query needs a few words, at most {MAX_QUERY_CHARS} characters")
            found = self.search(query)
        if not found:
            return {"ok": True, "articles": [], "guidance": NOTHING_FOUND}
        shown = {article.id for article in found}
        return {
            "ok": True,
            "guidance": self.guidance,
            "articles": [
                {"id": article.id, "title": article.title, "text": article.body}
                if rank < FULL_ARTICLES
                else {"id": article.id, "title": article.title, "short_answer": article.short_answer}
                for rank, article in enumerate(found)
            ],
            "see_also": [{"id": name, "title": self.articles[name].title} for name in found[0].related if name not in shown],
        }
